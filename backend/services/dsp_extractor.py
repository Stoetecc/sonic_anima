"""Motor de Análisis Acústico (DSP) multi-formato (FLAC, WAV, MP3) con 2 Presets (FAST y DEEP).

Características clave de calidad de datos:
1. Compensación de banda frecuencial (20 Hz - 16 kHz) para métricas espectrales, evitando
   que el filtro paso-bajo de los archivos MP3 sesgue t-SNE/UMAP frente a los FLAC Hi-Res.
2. Agregación estadística completa por ventana temporal (Media, Desviación Estándar,
   Mediana, Percentil 10 y Percentil 90) para distinguir canciones progresivas/dinámicas
   de canciones de intensidad constante.
3. Dos niveles de profundidad: FAST (Dominio Temporal) y DEEP (Espectral completo + 20 MFCCs +
   Separación Armónico-Percusiva HPSS + Embeddings MERT/CLAP/Beat This! en GPU CUDA).
"""

from math import gcd
import os

for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

# Evitar crash AVX-512 (0xC0000005) en Numba/llvmlite sobre CPUs AMD Zen 4 en Windows
os.environ.setdefault("NUMBA_CPU_NAME", "skylake")

from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np

from config import (
    BEAT_THIS_CHECKPOINT,
    BEAT_THIS_MAX_DURATION_SEC,
    BEAT_THIS_SAMPLE_RATE,
    CLAP_FALLBACK_MODEL_ID,
    CLAP_MODEL_ID,
    CLAP_NUM_WINDOWS,
    CLAP_SAMPLE_RATE,
    CLAP_WINDOW_SEC,
    FAIR_BAND_FMAX_HZ,
    FAIR_BAND_FMIN_HZ,
    MERT_EMBEDDING_DIM,
    MERT_MODEL_ID,
    MERT_NUM_WINDOWS,
    MERT_SAMPLE_RATE,
    MERT_WINDOW_SEC,
    MODEL_CACHE_DIR,
    PRESET_CONFIGS,
    PRESET_QUALITY_RANK,
)

import re
warnings.filterwarnings("ignore")

from database import compute_partial_hash

PITCH_CLASS_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Perfiles de ponderación armónica Krumhansl-Schmuckler (K-S) para correlación tonal de 12 clases de tono
_KS_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float32)
_KS_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float32)

# Mapeos exactos de Tonalidad a Notación Camelot Wheel (ROADMAP-006)
_CAMELOT_MAJOR = {
    0: "8B",   # C
    1: "3B",   # C#
    2: "10B",  # D
    3: "5B",   # D#
    4: "12B",  # E
    5: "7B",   # F
    6: "2B",   # F#
    7: "9B",   # G
    8: "4B",   # G#
    9: "11B",  # A
    10: "6B",  # A#
    11: "1B",  # B
}

_CAMELOT_MINOR = {
    0: "5A",   # C
    1: "12A",  # C#
    2: "7A",   # D
    3: "2A",   # D#
    4: "9A",   # E
    5: "4A",   # F
    6: "11A",  # F#
    7: "6A",   # G
    8: "1A",   # G#
    9: "8A",   # A
    10: "3A",  # A#
    11: "10A", # B
}

# Expresiones regulares para detección heurística de grabaciones en directo (TASK-014)
_LIVE_REGEX = re.compile(
    r"(?:\b|_)(live(?:[ _](?:at|from|in|version|sessions?))?|en[ _]vivo|ao[ _]vivo|in[ _]concert|en[ _]directo|bootleg|unplugged)(?:\b|_)|\[(?:live|en[ _]vivo|en[ _]directo)\]|\((?:live|en[ _]vivo|en[ _]directo)\)",
    re.IGNORECASE,
)

# Expresiones regulares para atajo heurístico Instrumental vs Vocal (TASK-009 Fast-Path)
_INSTRUMENTAL_REGEX = re.compile(
    r"(?:\b|_)instrumental(?:e?s)?(?:\b|_)",
    re.IGNORECASE,
)


def detect_is_live(title: str, album: str, file_name: str) -> bool:
    """Detecta de forma heurística y precisa si una pista corresponde a una grabación en directo (TASK-014)."""
    comb = f"{title} {album} {file_name}".strip()
    return bool(_LIVE_REGEX.search(comb))


def detect_is_instrumental_tags(title: str, album: str, file_name: str) -> bool:
    """Atajo (Fast-path) por metadatos para pistas puramente instrumentales (TASK-009)."""
    comb = f"{title} {album} {file_name}".strip()
    return bool(_INSTRUMENTAL_REGEX.search(comb))


def estimate_key_and_camelot(chroma_12: np.ndarray) -> Tuple[int, str, str, str, float]:
    """
    Calcula la tónica, el modo (Mayor vs. Menor), el nombre de la clave y el código Camelot (ROADMAP-006)
    usando la correlación de Pearson de los perfiles Krumhansl-Schmuckler sobre los 12 semitonos.
    Devuelve (pitch_class_idx, 'Major'|'Minor', 'C Major', '8B', key_correlation).
    """
    c_arr = np.asarray(chroma_12, dtype=np.float32).ravel()
    if c_arr.size != 12:
        return 0, "Major", "C Major", "8B", 0.0

    chroma_mean = np.mean(c_arr)
    chroma_c = c_arr - chroma_mean
    chroma_std = np.std(c_arr) + 1e-9

    best_corr = -2.0
    best_root = 0
    best_mode = "Major"

    for r in range(12):
        # Escala Mayor rotada r semitonos
        maj_rot = np.roll(_KS_MAJOR_PROFILE, r)
        maj_c = maj_rot - np.mean(maj_rot)
        maj_corr = float(np.dot(chroma_c, maj_c) / (chroma_std * np.std(maj_rot) * 12.0))
        if maj_corr > best_corr:
            best_corr = maj_corr
            best_root = r
            best_mode = "Major"

        # Escala Menor rotada r semitonos
        min_rot = np.roll(_KS_MINOR_PROFILE, r)
        min_c = min_rot - np.mean(min_rot)
        min_corr = float(np.dot(chroma_c, min_c) / (chroma_std * np.std(min_rot) * 12.0))
        if min_corr > best_corr:
            best_corr = min_corr
            best_root = r
            best_mode = "Minor"

    camelot = _CAMELOT_MAJOR[best_root] if best_mode == "Major" else _CAMELOT_MINOR[best_root]
    key_name = f"{PITCH_CLASS_NAMES[best_root]} {best_mode}"
    return best_root, best_mode, key_name, camelot, round(best_corr, 4)

_CLAP_LOCK = threading.Lock()
_CLAP_STATE: Dict[str, Any] = {
    "loaded": False,
    "model_id": CLAP_MODEL_ID,
    "device": "cpu",
    "processor": None,
    "model": None,
    "error": None,
}

_MERT_LOCK = threading.Lock()
_MERT_STATE: Dict[str, Any] = {
    "loaded": False,
    "model_id": MERT_MODEL_ID,
    "device": "cpu",
    "processor": None,
    "model": None,
    "error": None,
}

_BEAT_THIS_LOCK = threading.Lock()
_BEAT_THIS_STATE: Dict[str, Any] = {
    "loaded": False,
    "checkpoint": BEAT_THIS_CHECKPOINT,
    "device": "cpu",
    "model": None,
    "error": None,
}


def unload_dsp_neural_models() -> None:
    """Libera CLAP, MERT y Beat This! de RAM/VRAM tras finalizar un análisis DSP profundo."""
    import gc

    freed_any = False
    with _CLAP_LOCK:
        if _CLAP_STATE.get("model") is not None or _CLAP_STATE.get("processor") is not None:
            freed_any = True
        _CLAP_STATE["model"] = None
        _CLAP_STATE["processor"] = None
        _CLAP_STATE["loaded"] = False
        _CLAP_STATE["device"] = "cpu"
        _CLAP_STATE["error"] = None

    with _MERT_LOCK:
        if _MERT_STATE.get("model") is not None or _MERT_STATE.get("processor") is not None:
            freed_any = True
        _MERT_STATE["model"] = None
        _MERT_STATE["processor"] = None
        _MERT_STATE["loaded"] = False
        _MERT_STATE["device"] = "cpu"
        _MERT_STATE["error"] = None

    with _BEAT_THIS_LOCK:
        if _BEAT_THIS_STATE.get("model") is not None:
            freed_any = True
        _BEAT_THIS_STATE["model"] = None
        _BEAT_THIS_STATE["loaded"] = False
        _BEAT_THIS_STATE["device"] = "cpu"
        _BEAT_THIS_STATE["error"] = None

    if freed_any:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass


class CudaFatalHardwareError(RuntimeError):
    """Excepción específica cuando la GPU CUDA sufre un fallo crítico/irrecuperable de VRAM o driver."""
    pass


def is_fatal_cuda_error(exc: Exception) -> bool:
    """Detecta si una excepción proviene de un fallo crítico/irrecuperable de la GPU CUDA (ECC, OOM, Driver crash)."""
    msg = str(exc).lower()
    fatal_keywords = [
        "cuda error",
        "uncorrectable ecc",
        "device-side assert",
        "all cuda-capable devices are busy",
        "cuda out of memory",
        "illegal memory access",
        "an illegal instruction",
        "driver shutting down",
        "misaligned address",
    ]
    return any(k in msg for k in fatal_keywords)


def check_cuda_hardware_health() -> Tuple[bool, Optional[str]]:
    """
    Comprueba activamente la operatividad real de la GPU CUDA ejecutando una micro-operación en VRAM.
    Detecta de inmediato errores ECC, cuelgues del driver y falta de memoria.
    Devuelve (True, None) si la GPU está 100% sana, o (False, mensaje_error) si ha fallado.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return False, "CUDA no está disponible en este sistema."

        with torch.inference_mode():
            t = torch.zeros(4, device="cuda", dtype=torch.float32)
            _ = torch.sum(t).item()
            del t
        return True, None
    except Exception as exc:
        err_msg = str(exc)
        return False, f"Fallo de GPU/CUDA detectado: {err_msg}"



def compute_window_statistics(values: np.ndarray) -> Dict[str, float]:
    """Calcula Media, Desviación Estándar, Mediana, Percentil 10 y Percentil 90."""
    clean = np.asarray(values, dtype=np.float64).ravel()
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "p10": 0.0, "p90": 0.0}
    p10, median, p90 = np.percentile(clean, [10.0, 50.0, 90.0])
    return {
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean)),
        "median": float(median),
        "p10": float(p10),
        "p90": float(p90),
    }


def extract_file_metadata(file_path: Path) -> Dict[str, Any]:
    """Extrae metadatos Vorbis/ID3/MP4, parámetros técnicos y preview WebP de carátula en una sola lectura."""
    meta: Dict[str, Any] = {
        "title": file_path.stem,
        "artist": "Unknown Artist",
        "album": file_path.parent.name or "Unknown Album",
        "genre": "Unknown",
        "year": None,
        "disc_number": None,
        "track_number": None,
        "format": file_path.suffix.lstrip(".").upper(),
        "bitrate_kbps": None,
        "sample_rate": None,
        "bit_depth": None,
        "channels": None,
        "duration_header_sec": 0.0,
        "partial_hash": "",
        "camelot_code": "",
        "musical_key": "",
        "is_live": False,
        "is_instrumental": False,
        "artwork_cache": None,
    }
    file_size: Optional[int] = None
    file_mtime: Optional[float] = None
    try:
        st = file_path.stat()
        file_size = int(st.st_size)
        file_mtime = float(st.st_mtime)
    except OSError:
        pass

    try:
        import mutagen

        audio = mutagen.File(str(file_path), easy=False)
        if audio is not None:
            if getattr(audio, "info", None):
                info = audio.info
                meta["sample_rate"] = getattr(info, "sample_rate", None)
                meta["channels"] = getattr(info, "channels", None)
                meta["bit_depth"] = getattr(info, "bits_per_sample", None)
                meta["duration_header_sec"] = float(getattr(info, "length", 0.0) or 0.0)
                bitrate = getattr(info, "bitrate", None)
                if bitrate:
                    meta["bitrate_kbps"] = int(round(bitrate / 1000.0))

            tags = audio.tags

            def _extract_tag_str(val: Any) -> str:
                if val is None:
                    return ""
                if hasattr(val, "text"):
                    txt = val.text
                    if isinstance(txt, (list, tuple)):
                        for item in txt:
                            s = str(item).strip()
                            if s:
                                return s
                        return ""
                    return str(txt).strip()
                if isinstance(val, (list, tuple)):
                    for item in val:
                        if isinstance(item, (list, tuple)) and item:
                            s = str(item[0]).strip()
                        else:
                            s = str(item).strip()
                        if s:
                            return s
                    return ""
                return str(val).strip()

            def _first_tag(keys: List[str], default: str) -> str:
                if not tags:
                    return default
                for k in keys:
                    val = None
                    try:
                        val = tags.get(k) if hasattr(tags, "get") else tags[k]
                    except Exception:
                        val = None
                    if val is not None:
                        parsed = _extract_tag_str(val)
                        if parsed:
                            return parsed
                return default

            meta["title"] = _first_tag(["title", "TITLE", "TIT2", "\xa9nam"], meta["title"])
            meta["artist"] = _first_tag(
                ["artist", "ARTIST", "TPE1", "albumartist", "ALBUMARTIST", "TPE2", "\xa9ART"],
                meta["artist"],
            )
            meta["album"] = _first_tag(["album", "ALBUM", "TALB", "\xa9alb"], meta["album"])
            meta["genre"] = _first_tag(["genre", "GENRE", "TCON", "\xa9gen"], meta["genre"])
            raw_date = _first_tag(["date", "DATE", "year", "YEAR", "TDRC", "TYER", "\xa9day"], "")
            if len(raw_date) >= 4 and raw_date[:4].isdigit():
                meta["year"] = int(raw_date[:4])

            def _parse_pos_tag(keys: List[str]) -> Optional[int]:
                if not tags:
                    return None
                for k in keys:
                    val = None
                    try:
                        val = tags.get(k) if hasattr(tags, "get") else tags[k]
                    except Exception:
                        val = None
                    if val is None:
                        continue
                    # Soporte tuplas MP4 (trkn / disk -> [(num, total)])
                    if isinstance(val, (list, tuple)) and val and isinstance(val[0], (list, tuple)) and val[0]:
                        try:
                            iv = int(val[0][0])
                            if iv > 0:
                                return iv
                        except Exception:
                            pass
                    raw_val = _extract_tag_str(val)
                    if raw_val:
                        head = raw_val.split("/")[0].strip()
                        if head.isdigit() and int(head) > 0:
                            return int(head)
                return None

            meta["disc_number"] = _parse_pos_tag(["discnumber", "DISCNUMBER", "TPOS", "disk"])
            meta["track_number"] = _parse_pos_tag(["tracknumber", "TRACKNUMBER", "TRCK", "trkn"])

            # Reutilizar exactamente el mismo objeto mutagen ya abierto para generar previews WebP de carátula
            try:
                from services.artwork_service import cache_embedded_artwork_from_mutagen

                meta["artwork_cache"] = cache_embedded_artwork_from_mutagen(
                    audio,
                    str(file_path),
                    file_size=file_size,
                    file_mtime=file_mtime,
                )
            except Exception:
                meta["artwork_cache"] = None
    except Exception:
        pass

    # Hash parcial ultra-rápido para indexación persistente e inmutable (TASK-001)
    meta["partial_hash"] = compute_partial_hash(file_path)

    # Heurística Live (TASK-014) y Fast-path Instrumental (TASK-009)
    meta["is_live"] = detect_is_live(meta["title"], meta["album"], file_path.name)
    meta["is_instrumental"] = detect_is_instrumental_tags(meta["title"], meta["album"], file_path.name)

    return meta


def load_audio_file_fast(
    file_path: Path,
    target_sr: int,
    offset: float = 0.0,
    duration: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """
    Carga de audio optimizada de alto rendimiento para unidades locales y SMB/UNC en red.
    Usa soundfile.read en lectura lineal continua (evitando los seeks destructivos de red)
    y realiza conversión a mono y remuestreo solo si es estrictamente necesario.
    Si falla (p. ej. codecs exóticos o cabeceras corruptas), recurre a librosa.load como respaldo.
    """
    try:
        import soundfile as sf

        if offset <= 0.0 and duration is None:
            data, native_sr = sf.read(str(file_path), dtype="float32", always_2d=False)
            if data.ndim > 1:
                y = np.mean(data, axis=1)
                del data
            else:
                y = data

            if native_sr == target_sr:
                return y.astype(np.float32), target_sr

            import librosa

            return librosa.resample(y, orig_sr=native_sr, target_sr=target_sr).astype(np.float32), target_sr
        else:
            info = sf.info(str(file_path))
            native_sr = int(info.samplerate)
            start_frame = int(round(offset * native_sr))
            frames_to_read = int(round(duration * native_sr)) if duration is not None else -1
            data, _ = sf.read(
                str(file_path),
                start=start_frame,
                frames=frames_to_read,
                dtype="float32",
                always_2d=False,
            )
            if data.ndim > 1:
                y = np.mean(data, axis=1)
                del data
            else:
                y = data

            if native_sr == target_sr:
                return y.astype(np.float32), target_sr

            import librosa

            return librosa.resample(y, orig_sr=native_sr, target_sr=target_sr).astype(np.float32), target_sr
    except Exception:
        import librosa

        y, sr = librosa.load(
            str(file_path),
            sr=target_sr,
            mono=True,
            offset=offset,
            duration=duration,
        )
        return y, sr


def _apply_fair_band_filter(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Aplica un filtro paso-bajo en FAIR_BAND_FMAX_HZ (16 kHz) cuando la tasa de muestreo
    permite frecuencias superiores, igualando las condiciones espectrales entre MP3 y FLAC.
    """
    nyquist = 0.5 * sr
    if nyquist <= FAIR_BAND_FMAX_HZ + 200.0:
        return y
    try:
        from scipy.signal import butter, sosfilt

        sos = butter(6, FAIR_BAND_FMAX_HZ / nyquist, btype="lowpass", output="sos")
        return sosfilt(sos, y).astype(np.float32)
    except Exception:
        return y


def get_neural_model_status() -> Dict[str, Any]:
    """Devuelve el estado actual del modelo neuronal LAION-CLAP en memoria/GPU."""
    return {
        "loaded": bool(_CLAP_STATE["loaded"]),
        "model_id": str(_CLAP_STATE["model_id"]),
        "device": str(_CLAP_STATE["device"]),
        "error": _CLAP_STATE["error"],
    }


def ensure_clap_model_loaded() -> Dict[str, Any]:
    """
    Carga bajo demanda (Singleton thread-safe) el modelo preentrenado LAION-CLAP Music
    en GPU CUDA (o CPU como respaldo) almacenando los pesos en caché local.
    """
    if _CLAP_STATE["loaded"] and _CLAP_STATE["model"] is not None:
        return get_neural_model_status()

    with _CLAP_LOCK:
        if _CLAP_STATE["loaded"] and _CLAP_STATE["model"] is not None:
            return get_neural_model_status()

        try:
            import torch
            from transformers import ClapModel, ClapProcessor

            MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
            device = torch.device(device_str)

            chosen_id: Optional[str] = None
            last_err: Optional[Exception] = None
            for candidate_id in (CLAP_MODEL_ID, CLAP_FALLBACK_MODEL_ID):
                try:
                    try:
                        processor = ClapProcessor.from_pretrained(
                            candidate_id,
                            cache_dir=str(MODEL_CACHE_DIR),
                            local_files_only=True,
                        )
                        try:
                            model = ClapModel.from_pretrained(
                                candidate_id,
                                cache_dir=str(MODEL_CACHE_DIR),
                                local_files_only=True,
                                use_safetensors=True,
                            )
                        except Exception:
                            model = ClapModel.from_pretrained(
                                candidate_id,
                                cache_dir=str(MODEL_CACHE_DIR),
                                local_files_only=True,
                                use_safetensors=False,
                            )
                    except Exception:
                        processor = ClapProcessor.from_pretrained(
                            candidate_id,
                            cache_dir=str(MODEL_CACHE_DIR),
                        )
                        try:
                            model = ClapModel.from_pretrained(
                                candidate_id,
                                cache_dir=str(MODEL_CACHE_DIR),
                                use_safetensors=True,
                            )
                        except Exception:
                            model = ClapModel.from_pretrained(
                                candidate_id,
                                cache_dir=str(MODEL_CACHE_DIR),
                                use_safetensors=False,
                            )
                    model.to(device)
                    model.eval()
                    chosen_id = candidate_id
                    _CLAP_STATE["processor"] = processor
                    _CLAP_STATE["model"] = model
                    _CLAP_STATE["model_id"] = chosen_id
                    _CLAP_STATE["device"] = (
                        f"cuda ({torch.cuda.get_device_name(0)})" if device_str == "cuda" else "cpu"
                    )
                    _CLAP_STATE["loaded"] = True
                    _CLAP_STATE["error"] = None
                    break
                except Exception as exc:
                    last_err = exc

            if not _CLAP_STATE["loaded"] and last_err is not None:
                _CLAP_STATE["error"] = str(last_err)
        except Exception as exc:
            _CLAP_STATE["error"] = str(exc)

        return get_neural_model_status()


def get_mert_model_status() -> Dict[str, Any]:
    """Devuelve el estado actual del modelo neuronal MERT en memoria/GPU."""
    return {
        "loaded": bool(_MERT_STATE["loaded"]),
        "model_id": str(_MERT_STATE["model_id"]),
        "device": str(_MERT_STATE["device"]),
        "error": _MERT_STATE["error"],
    }


def ensure_mert_model_loaded() -> Dict[str, Any]:
    """
    Carga bajo demanda (Singleton thread-safe) el modelo fundacional MERT-v1-330M
    en GPU CUDA (o CPU como respaldo) utilizando la caché local.
    """
    if _MERT_STATE["loaded"] and _MERT_STATE["model"] is not None:
        return get_mert_model_status()

    with _MERT_LOCK:
        if _MERT_STATE["loaded"] and _MERT_STATE["model"] is not None:
            return get_mert_model_status()

        try:
            import torch
            from transformers import AutoModel, Wav2Vec2FeatureExtractor

            MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
            device = torch.device(device_str)

            processor = Wav2Vec2FeatureExtractor.from_pretrained(
                MERT_MODEL_ID,
                cache_dir=str(MODEL_CACHE_DIR),
                trust_remote_code=True,
            )
            model = AutoModel.from_pretrained(
                MERT_MODEL_ID,
                cache_dir=str(MODEL_CACHE_DIR),
                trust_remote_code=True,
            )
            model.to(device)
            model.eval()

            _MERT_STATE["processor"] = processor
            _MERT_STATE["model"] = model
            _MERT_STATE["model_id"] = MERT_MODEL_ID
            _MERT_STATE["device"] = (
                f"cuda ({torch.cuda.get_device_name(0)})" if device_str == "cuda" else "cpu"
            )
            _MERT_STATE["loaded"] = True
            _MERT_STATE["error"] = None
        except Exception as exc:
            _MERT_STATE["error"] = str(exc)

        return get_mert_model_status()


def get_beat_this_model_status() -> Dict[str, Any]:
    """Devuelve el estado actual del modelo neuronal Beat This! en memoria/GPU."""
    return {
        "loaded": bool(_BEAT_THIS_STATE["loaded"]),
        "checkpoint": str(_BEAT_THIS_STATE["checkpoint"]),
        "device": str(_BEAT_THIS_STATE["device"]),
        "error": _BEAT_THIS_STATE["error"],
    }


def ensure_beat_this_model_loaded() -> Dict[str, Any]:
    """
    Carga bajo demanda (Singleton thread-safe) el modelo Beat This! (Rotary Transformer)
    en GPU CUDA FP16 (o CPU como respaldo) utilizando el checkpoint pre-descargado.
    """
    if _BEAT_THIS_STATE["loaded"] and _BEAT_THIS_STATE["model"] is not None:
        return get_beat_this_model_status()

    with _BEAT_THIS_LOCK:
        if _BEAT_THIS_STATE["loaded"] and _BEAT_THIS_STATE["model"] is not None:
            return get_beat_this_model_status()

        try:
            import torch
            from beat_this.inference import Audio2Beats

            device_str = "cuda" if torch.cuda.is_available() else "cpu"
            model = Audio2Beats(
                checkpoint_path=BEAT_THIS_CHECKPOINT,
                device=device_str,
                float16=(device_str == "cuda"),
                dbn=False,
            )
            _BEAT_THIS_STATE["model"] = model
            _BEAT_THIS_STATE["device"] = (
                f"cuda ({torch.cuda.get_device_name(0)})" if device_str == "cuda" else "cpu"
            )
            _BEAT_THIS_STATE["loaded"] = True
            _BEAT_THIS_STATE["error"] = None
        except Exception as exc:
            _BEAT_THIS_STATE["error"] = str(exc)

        return get_beat_this_model_status()


def calculate_rhythm_metrics_from_beats(
    beats: np.ndarray,
    downbeats: np.ndarray,
    fallback_bpm: float = 120.0,
) -> Dict[str, float]:
    """
    Calcula BPM robusto (libre de saltos y outliers de octava), estabilidad de pulso (0-1),
    pulsos por compás dominante (beats_per_bar) y complejidad métrica (meter_complexity).
    """
    beats_arr = np.asarray(beats, dtype=np.float64).ravel()
    downbeats_arr = np.asarray(downbeats, dtype=np.float64).ravel()

    if len(beats_arr) < 4:
        return {
            "bpm": round(float(fallback_bpm), 3),
            "beat_stability": 0.5,
            "beats_per_bar": 4.0,
            "meter_complexity": 0.0,
            "bpm_neural": 0.0,
        }

    # Intervalos entre pulsos (IBI en segundos)
    ibis = np.diff(beats_arr)
    # Filtrar pausas o silencios/cortes largos: [0.18s, 2.0s] -> [30 BPM, 333 BPM]
    valid_mask = (ibis >= 0.18) & (ibis <= 2.0)
    valid_ibis = ibis[valid_mask]

    if len(valid_ibis) < 3:
        return {
            "bpm": round(float(fallback_bpm), 3),
            "beat_stability": 0.5,
            "beats_per_bar": 4.0,
            "meter_complexity": 0.0,
            "bpm_neural": 0.0,
        }

    # Rango intercuartílico (P25 - P75) para estabilidad y eliminación de anomalías
    p25_ibi = float(np.percentile(valid_ibis, 25.0))
    p75_ibi = float(np.percentile(valid_ibis, 75.0))
    med_ibi = float(np.median(valid_ibis))
    iqr_ibi = max(0.0, p75_ibi - p25_ibi)

    core_ibis = valid_ibis[(valid_ibis >= p25_ibi) & (valid_ibis <= p75_ibi)]
    chosen_ibi = float(np.mean(core_ibis)) if len(core_ibis) > 0 else med_ibi
    computed_bpm = float(np.clip(60.0 / max(1e-6, chosen_ibi), 30.0, 330.0))

    # Regularidad / Estabilidad del pulso: relación entre dispersión y el periodo medio
    stability = float(np.clip(1.0 - (iqr_ibi / (med_ibi + 1e-6)), 0.0, 1.0))

    # Compás dominante y variabilidad métrica
    beats_per_bar = 4.0
    meter_complexity = 0.0

    if len(downbeats_arr) >= 2:
        counts: List[int] = []
        for i in range(len(downbeats_arr) - 1):
            t_start = downbeats_arr[i]
            t_end = downbeats_arr[i + 1]
            b_in_bar = np.sum((beats_arr >= t_start - 0.02) & (beats_arr < t_end - 0.02))
            if 2 <= b_in_bar <= 16:
                counts.append(int(b_in_bar))

        if len(counts) >= 2:
            counts_np = np.array(counts, dtype=np.int32)
            vals, freqs = np.unique(counts_np, return_counts=True)
            dominant_bar = float(vals[np.argmax(freqs)])
            beats_per_bar = dominant_bar

            # Tasa de alternancia de compás (ej. 5/8 a 7/8 en Tool)
            transitions = float(np.sum(counts_np[:-1] != counts_np[1:]) / float(len(counts_np) - 1))
            non_standard = 0.2 if dominant_bar not in (3.0, 4.0) else 0.0
            unique_ratio = float(len(vals) / float(len(counts_np)))
            meter_complexity = float(np.clip(0.6 * transitions + 0.25 * unique_ratio + non_standard, 0.0, 1.0))

    return {
        "bpm": round(computed_bpm, 3),
        "beat_stability": round(stability, 4),
        "beats_per_bar": round(beats_per_bar, 2),
        "meter_complexity": round(meter_complexity, 4),
        "bpm_neural": 1.0,
    }


def compute_beat_this_metrics_batched(
    batch_items: List[Tuple[np.ndarray, float]],
) -> List[Dict[str, float]]:
    """
    Ejecuta Beat This! (Rotary Transformer en GPU CUDA con FP16) para extraer
    pulsos, compases, BPM robusto, estabilidad de pulso, compás dominante y complejidad métrica.
    batch_items: lista de tuplas (y_22k, fallback_bpm)
    """
    if not batch_items:
        return []

    status = ensure_beat_this_model_loaded()
    model = _BEAT_THIS_STATE["model"]
    if not status["loaded"] or model is None:
        return [
            {
                "bpm": round(float(fb_bpm), 3),
                "beat_stability": 0.5,
                "beats_per_bar": 4.0,
                "meter_complexity": 0.0,
                "bpm_neural": 0.0,
            }
            for _, fb_bpm in batch_items
        ]

    results = []
    with _BEAT_THIS_LOCK:
        for y_22k, fallback_bpm in batch_items:
            try:
                beats, downbeats = model(y_22k, BEAT_THIS_SAMPLE_RATE)
                metrics = calculate_rhythm_metrics_from_beats(
                    beats=beats,
                    downbeats=downbeats,
                    fallback_bpm=fallback_bpm,
                )
                results.append(metrics)
            except Exception as exc:
                if is_fatal_cuda_error(exc):
                    raise CudaFatalHardwareError(f"Fallo crítico en GPU CUDA durante inferencia Beat This!: {exc}")
                results.append({
                    "bpm": round(float(fallback_bpm), 3),
                    "beat_stability": 0.5,
                    "beats_per_bar": 4.0,
                    "meter_complexity": 0.0,
                    "bpm_neural": 0.0,
                })

    return results


def _extract_multiwindow_chunks_48k(y: np.ndarray, sr: int) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Extrae hasta CLAP_NUM_WINDOWS (4) fragmentos representativos de 10s a lo largo de la canción
    (15%, 38%, 62%, 85% de la duración) y los remuestrea de forma exacta a 48 kHz con scipy.
    Devuelve la lista de ventanas a 48 kHz y los pesos de energía RMS de cada ventana.
    """
    from scipy.signal import resample_poly

    win_samples_src = int(round(CLAP_WINDOW_SEC * sr))
    total_samples = len(y)

    if total_samples <= int(win_samples_src * 1.15):
        if total_samples < win_samples_src:
            padded = np.zeros(win_samples_src, dtype=np.float32)
            padded[:total_samples] = y
            raw_chunks = [padded]
        else:
            start = (total_samples - win_samples_src) // 2
            raw_chunks = [y[start : start + win_samples_src]]
    else:
        max_start = total_samples - win_samples_src
        anchors = np.linspace(0.15, 0.85, num=CLAP_NUM_WINDOWS)
        raw_chunks = []
        for ratio in anchors:
            st = int(round(ratio * max_start))
            raw_chunks.append(y[st : st + win_samples_src])

    g = gcd(int(CLAP_SAMPLE_RATE), int(sr))
    up = int(CLAP_SAMPLE_RATE) // g
    down = int(sr) // g

    chunks_48k: List[np.ndarray] = []
    rms_weights: List[float] = []
    for ch in raw_chunks:
        ch_f32 = np.asarray(ch, dtype=np.float32)
        rms_val = float(np.sqrt(np.mean(np.square(ch_f32))) + 1e-6)
        rms_weights.append(rms_val)
        if up == down:
            chunks_48k.append(ch_f32)
        else:
            resampled = resample_poly(ch_f32, up, down).astype(np.float32)
            chunks_48k.append(resampled)

    weights_arr = np.asarray(rms_weights, dtype=np.float32)
    weights_arr = weights_arr / (np.sum(weights_arr) + 1e-8)
    return chunks_48k, weights_arr


def _extract_multiwindow_chunks_24k(
    y: Optional[np.ndarray],
    sr: int,
    precomputed_chunks_48k: Optional[List[np.ndarray]] = None,
) -> List[np.ndarray]:
    """
    Extrae hasta MERT_NUM_WINDOWS (4) fragmentos de 10s remuestreados de forma exacta a 24 kHz
    (frecuencia de muestreo requerida por MERT-v1-330M).
    Si precomputed_chunks_48k está presente, diezma de 48 kHz a 24 kHz directamente (factor entero 2:1)
    evitando rehacer el sliceado y remuestreo pesado desde la pista original.
    """
    from scipy.signal import resample_poly

    target_samples_24k = int(round(MERT_WINDOW_SEC * MERT_SAMPLE_RATE))

    if precomputed_chunks_48k is not None:
        chunks_24k: List[np.ndarray] = []
        for ch in precomputed_chunks_48k:
            resampled = resample_poly(ch, 1, 2).astype(np.float32)
            if len(resampled) > target_samples_24k:
                resampled = resampled[:target_samples_24k]
            elif len(resampled) < target_samples_24k:
                resampled = np.pad(resampled, (0, target_samples_24k - len(resampled)))
            chunks_24k.append(resampled)
        return chunks_24k

    assert y is not None, "Se debe proporcionar 'y' o 'precomputed_chunks_48k'"
    win_samples_src = int(round(MERT_WINDOW_SEC * sr))
    total_samples = len(y)

    if total_samples <= int(win_samples_src * 1.15):
        if total_samples < win_samples_src:
            padded = np.zeros(win_samples_src, dtype=np.float32)
            padded[:total_samples] = y
            raw_chunks = [padded]
        else:
            start = (total_samples - win_samples_src) // 2
            raw_chunks = [y[start : start + win_samples_src]]
    else:
        max_start = total_samples - win_samples_src
        anchors = np.linspace(0.15, 0.85, num=MERT_NUM_WINDOWS)
        raw_chunks = []
        for ratio in anchors:
            st = int(round(ratio * max_start))
            raw_chunks.append(y[st : st + win_samples_src])

    g = gcd(int(MERT_SAMPLE_RATE), int(sr))
    up = int(MERT_SAMPLE_RATE) // g
    down = int(sr) // g

    chunks_24k = []
    for ch in raw_chunks:
        ch_f32 = np.asarray(ch, dtype=np.float32)
        if up == down:
            resampled = ch_f32
        else:
            resampled = resample_poly(ch_f32, up, down).astype(np.float32)
        if len(resampled) > target_samples_24k:
            resampled = resampled[:target_samples_24k]
        elif len(resampled) < target_samples_24k:
            resampled = np.pad(resampled, (0, target_samples_24k - len(resampled)))
        chunks_24k.append(resampled)

    return chunks_24k


def _compute_fallback_spectral_embedding(
    mel_spec_db: np.ndarray,
    mfcc: np.ndarray,
    chroma: np.ndarray,
) -> List[float]:
    """Respaldo estadístico determinista (64 dims) en caso de ejecución sin modelo neuronal."""
    mel_m = np.mean(mel_spec_db, axis=1)[:20]
    mel_s = np.std(mel_spec_db, axis=1)[:12]
    mfcc_m = np.mean(mfcc, axis=1)[:20]
    chroma_m = np.mean(chroma, axis=1)[:12]
    vec = np.concatenate([mel_m, mel_s, mfcc_m, chroma_m])
    norm = np.linalg.norm(vec) + 1e-8
    return [float(round(x, 6)) for x in (vec / norm).tolist()]


def init_dsp_worker_process() -> None:
    """
    Inicializador de cada proceso worker en ProcessPoolExecutor.
    Fija a 1 los hilos internos de BLAS/OpenMP/Numba para evitar sobre-suscripción de CPU
    cuando corren N procesos en paralelo, pre-importa librerías científicas y pre-calienta
    las funciones JIT de Numba/Librosa para evitar picos de compilación en el primer lote.
    """
    for env_var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[env_var] = "1"
    try:
        import librosa
        import mutagen  # noqa: F401
        from scipy import signal  # noqa: F401

        # Pre-calentar compilación JIT de Numba en librosa (beat_track, onset, stft)
        dummy_y = np.zeros(22050 * 2, dtype=np.float32)
        dummy_S = np.abs(librosa.stft(dummy_y, n_fft=2048, hop_length=512)).astype(np.float32)
        dummy_mel = librosa.feature.melspectrogram(S=np.square(dummy_S), sr=22050, n_mels=64)
        dummy_db = librosa.power_to_db(dummy_mel, ref=np.max)
        dummy_env = librosa.onset.onset_strength(S=dummy_db, sr=22050, hop_length=512)
        librosa.beat.beat_track(onset_envelope=dummy_env, sr=22050, hop_length=512)
        librosa.feature.chroma_stft(S=np.square(dummy_S), sr=22050)
    except Exception:
        pass


def compute_hpss_energies_exact(
    S_fair: np.ndarray,
    kernel_size: int = 31,
) -> Tuple[float, float]:
    """
    Calcula las energías Armónica y Percusiva mediante Separación Armónico-Percusiva (HPSS)
    100% exacta e idéntica a `librosa.decompose.hpss(S_fair, kernel_size=31, power=2.0, margin=1.0)`.
    Si hay GPU CUDA disponible, ejecuta el filtro de mediana 2D con reflexión
    exacta y soft-masking en VRAM por bloques temporales (chunking de 2048 frames), evitando
    picos de varios GB de VRAM/RAM en canciones largas y manteniendo 0% de pérdida matemática.
    Si no hay GPU disponible, usa `librosa.decompose.hpss` en CPU.
    """
    try:
        import torch

        if torch.cuda.is_available():
            half = kernel_size // 2
            n_f, n_t = S_fair.shape
            with _CLAP_LOCK, torch.inference_mode():
                device = torch.device("cuda")
                t_S = torch.from_numpy(S_fair).to(device, dtype=torch.float32, non_blocking=True)

                # Reflexión simétrica idéntica a scipy.ndimage.median_filter(..., mode='reflect')
                idx_t = torch.arange(-half, n_t + half, device=device)
                idx_t = torch.where(idx_t < 0, -idx_t - 1, idx_t)
                idx_t = torch.where(idx_t >= n_t, 2 * n_t - idx_t - 1, idx_t)

                idx_f = torch.arange(-half, n_f + half, device=device)
                idx_f = torch.where(idx_f < 0, -idx_f - 1, idx_f)
                idx_f = torch.where(idx_f >= n_f, 2 * n_f - idx_f - 1, idx_f)

                # Procesamiento por bloques temporales (2048 frames ≈ 47s) para mantener el uso
                # de VRAM < 200 MB incluso en pistas progresivas de 20+ minutos
                harm_energy = 0.0
                perc_energy = 0.0
                chunk_t = 2048
                for t0 in range(0, n_t, chunk_t):
                    t1 = min(n_t, t0 + chunk_t)
                    sub_idx_t = idx_t[t0 : t1 + 2 * half]
                    harm_c = t_S[:, sub_idx_t].unfold(1, kernel_size, 1).median(dim=-1).values
                    perc_c = t_S[idx_f, t0:t1].unfold(0, kernel_size, 1).median(dim=-1).values

                    # Softmask de Wiener con power=2.0 (estándar exacto de librosa)
                    h2 = torch.square(harm_c)
                    p2 = torch.square(perc_c)
                    denom = h2 + p2 + 1e-10
                    s_c = t_S[:, t0:t1]
                    s_h = s_c * (h2 / denom)
                    s_p = s_c * (p2 / denom)
                    harm_energy += float(torch.sum(torch.square(s_h)).item())
                    perc_energy += float(torch.sum(torch.square(s_p)).item())
                    del harm_c, perc_c, h2, p2, denom, s_c, s_h, s_p

                del t_S, idx_t, idx_f
                return harm_energy, perc_energy
    except Exception as exc:
        if is_fatal_cuda_error(exc):
            raise CudaFatalHardwareError(f"Fallo crítico en GPU CUDA durante HPSS: {exc}")
        pass

    import librosa

    S_harm, S_perc = librosa.decompose.hpss(S_fair, kernel_size=kernel_size)
    return float(np.sum(np.square(S_harm))), float(np.sum(np.square(S_perc)))


def _unwrap_clap_features(feat_out: Any) -> Any:
    """Extrae el tensor proyectado desde ClapModel (compatible con BaseModelOutputWithPooling en transformers 5.x)."""
    if hasattr(feat_out, "pooler_output") and feat_out.pooler_output is not None:
        return feat_out.pooler_output
    if isinstance(feat_out, (tuple, list)) and len(feat_out) > 0:
        return feat_out[0]
    return feat_out


def _get_clap_text_anchors(model: Any, processor: Any, device: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Obtiene o calcula una sola vez los embeddings textuales contrastados para detección vocal (TASK-009)."""
    anchors = _CLAP_STATE.get("text_anchors")
    if anchors is not None:
        return anchors
    try:
        import torch
        import torch.nn.functional as F

        with torch.inference_mode():
            t_inputs = processor(
                text=[
                    "purely instrumental music without vocals soundtrack orchestra background music",
                    "song with human vocals singing vocal speech lead singer lyrics",
                ],
                return_tensors="pt",
                padding=True,
            )
            t_dev = {k: v.to(device, non_blocking=True) for k, v in t_inputs.items()}
            use_fp16 = device.type == "cuda"
            if use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    t_feats = _unwrap_clap_features(model.get_text_features(**t_dev))
            else:
                t_feats = _unwrap_clap_features(model.get_text_features(**t_dev))
            t_norm = F.normalize(t_feats.float(), p=2, dim=-1)
            inst_emb = t_norm[0:1]
            voc_emb = t_norm[1:2]
            _CLAP_STATE["text_anchors"] = (inst_emb, voc_emb)
            return inst_emb, voc_emb
    except Exception:
        return None, None


def _run_clap_audio_processor(processor: Any, chunks: List[np.ndarray]) -> Any:
    """Llama a ClapProcessor usando `audio=` (transformers>=5) con fallback a `audios=`."""
    try:
        return processor(
            audio=chunks,
            sampling_rate=CLAP_SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
    except TypeError:
        return processor(
            audios=chunks,
            sampling_rate=CLAP_SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )


def compute_clap_embedding_from_chunks(
    chunks_48k: List[np.ndarray],
    weights_np: np.ndarray,
    fallback_embedding: List[float],
) -> Tuple[List[float], float, float]:
    """
    Ejecuta la inferencia neuronal LAION-CLAP en GPU CUDA (FP16 Tensor Cores)
    a partir de las ventanas de 48 kHz ya pre-extraídas y remuestreadas por un proceso CPU.
    Devuelve (vector_512_normalizado, variacion_temporal, clap_vocal_score).
    """
    status = ensure_clap_model_loaded()
    if not status["loaded"] or _CLAP_STATE["model"] is None or _CLAP_STATE["processor"] is None:
        return fallback_embedding, 0.0, 0.5

    try:
        import torch
        import torch.nn.functional as F

        processor = _CLAP_STATE["processor"]
        model = _CLAP_STATE["model"]

        inputs = _run_clap_audio_processor(processor, chunks_48k)

        with _CLAP_LOCK:
            device = next(model.parameters()).device
            inputs_dev = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
            use_fp16 = device.type == "cuda"
            with torch.inference_mode():
                if use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        audio_features = _unwrap_clap_features(model.get_audio_features(**inputs_dev))
                else:
                    audio_features = _unwrap_clap_features(model.get_audio_features(**inputs_dev))

                # Normalizar cada ventana en la hiperesfera unitaria (512 dims)
                win_embs = F.normalize(audio_features.float(), p=2, dim=-1)

                # Variación semántica entre secciones de la canción (1 - similitud coseno media)
                if win_embs.shape[0] > 1:
                    cos_sims = F.cosine_similarity(win_embs[:-1], win_embs[1:], dim=-1)
                    temporal_var = float(torch.clamp(1.0 - torch.mean(cos_sims), min=0.0).item())
                else:
                    temporal_var = 0.0

                # Agregación ponderada por energía RMS entre las ventanas de la pista + L2 norm
                w_tensor = torch.tensor(weights_np, dtype=torch.float32, device=device).unsqueeze(1)
                pooled = torch.sum(win_embs * w_tensor, dim=0, keepdim=True)
                normalized = F.normalize(pooled, p=2, dim=-1)

                # Zero-shot Vocal Score contrastado (TASK-009)
                clap_vocal_score = 0.5
                inst_emb, voc_emb = _get_clap_text_anchors(model, processor, device)
                if inst_emb is not None and voc_emb is not None:
                    sim_inst = float(torch.sum(normalized * inst_emb).item())
                    sim_voc = float(torch.sum(normalized * voc_emb).item())
                    diff = sim_voc - sim_inst
                    clap_vocal_score = round(float(1.0 / (1.0 + np.exp(-12.0 * diff))), 4)

                norm_np = normalized.squeeze(0).detach().cpu().numpy()

        emb_list = [float(round(x, 6)) for x in norm_np.tolist()]
        return emb_list, round(temporal_var, 5), clap_vocal_score
    except Exception as exc:
        if is_fatal_cuda_error(exc):
            raise CudaFatalHardwareError(f"Fallo crítico en GPU CUDA durante inferencia CLAP: {exc}")
        _CLAP_STATE["error"] = str(exc)
        return fallback_embedding, 0.0, 0.5


def compute_clap_embeddings_batched(
    batch_items: List[Tuple[List[np.ndarray], np.ndarray, List[float]]],
) -> List[Tuple[List[float], float, float]]:
    """
    Ejecuta la inferencia neuronal LAION-CLAP en GPU CUDA (FP16 Tensor Cores)
    agrupando múltiples canciones en un único lote forward (p. ej. 4 a 8 canciones = 16 a 32 ventanas).
    Devuelve lista de (embedding_512, variacion_temporal, clap_vocal_score).
    """
    if not batch_items:
        return []

    if len(batch_items) == 1:
        single = compute_clap_embedding_from_chunks(
            chunks_48k=batch_items[0][0],
            weights_np=batch_items[0][1],
            fallback_embedding=batch_items[0][2],
        )
        return [single]

    status = ensure_clap_model_loaded()
    if not status["loaded"] or _CLAP_STATE["model"] is None or _CLAP_STATE["processor"] is None:
        return [(item[2], 0.0, 0.5) for item in batch_items]

    try:
        import torch
        import torch.nn.functional as F

        processor = _CLAP_STATE["processor"]
        model = _CLAP_STATE["model"]

        all_chunks: List[np.ndarray] = []
        track_slices: List[Tuple[int, int]] = []
        cur_idx = 0
        for chunks, _, _ in batch_items:
            all_chunks.extend(chunks)
            track_slices.append((cur_idx, cur_idx + len(chunks)))
            cur_idx += len(chunks)

        inputs = _run_clap_audio_processor(processor, all_chunks)

        with _CLAP_LOCK:
            device = next(model.parameters()).device
            inputs_dev = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
            use_fp16 = device.type == "cuda"
            with torch.inference_mode():
                if use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        audio_features = _unwrap_clap_features(model.get_audio_features(**inputs_dev))
                else:
                    audio_features = _unwrap_clap_features(model.get_audio_features(**inputs_dev))

                all_win_embs = F.normalize(audio_features.float(), p=2, dim=-1)
                inst_emb, voc_emb = _get_clap_text_anchors(model, processor, device)

                results: List[Tuple[List[float], float, float]] = []
                for (start_i, end_i), (_, weights_np, fallback_emb) in zip(track_slices, batch_items):
                    win_embs = all_win_embs[start_i:end_i]
                    if win_embs.shape[0] > 1:
                        cos_sims = F.cosine_similarity(win_embs[:-1], win_embs[1:], dim=-1)
                        temporal_var = float(torch.clamp(1.0 - torch.mean(cos_sims), min=0.0).item())
                    else:
                        temporal_var = 0.0

                    w_tensor = torch.tensor(weights_np, dtype=torch.float32, device=device).unsqueeze(1)
                    pooled = torch.sum(win_embs * w_tensor, dim=0, keepdim=True)
                    normalized = F.normalize(pooled, p=2, dim=-1)

                    clap_vocal_score = 0.5
                    if inst_emb is not None and voc_emb is not None:
                        sim_inst = float(torch.sum(normalized * inst_emb).item())
                        sim_voc = float(torch.sum(normalized * voc_emb).item())
                        diff = sim_voc - sim_inst
                        clap_vocal_score = round(float(1.0 / (1.0 + np.exp(-12.0 * diff))), 4)

                    norm_np = normalized.squeeze(0).detach().cpu().numpy()
                    emb_list = [float(round(x, 6)) for x in norm_np.tolist()]
                    results.append((emb_list, round(temporal_var, 5), clap_vocal_score))

                return results
    except Exception as exc:
        if is_fatal_cuda_error(exc):
            raise CudaFatalHardwareError(f"Fallo crítico en GPU CUDA durante inferencia CLAP: {exc}")
        _CLAP_STATE["error"] = str(exc)
        return [(item[2], 0.0, 0.5) for item in batch_items]


def _compute_clap_gpu_deep_embedding(
    y: np.ndarray,
    sr: int,
    mel_spec_db: np.ndarray,
    mfcc: np.ndarray,
    chroma: np.ndarray,
) -> Tuple[List[float], float]:
    """
    Extrae el embedding semántico-musical de 512 dimensiones usando LAION-CLAP en GPU CUDA
    (con soporte FP16 Tensor Cores en CUDA) sobre múltiples ventanas de la canción.
    Devuelve (vector_512_normalizado, variacion_semantica_temporal).
    """
    fallback_emb = _compute_fallback_spectral_embedding(mel_spec_db, mfcc, chroma)
    chunks_48k, weights_np = _extract_multiwindow_chunks_48k(y, sr)
    return compute_clap_embedding_from_chunks(chunks_48k, weights_np, fallback_emb)


def compute_mert_embedding_from_chunks(
    chunks_24k: List[np.ndarray],
    fallback_embedding: Optional[List[float]] = None,
) -> List[float]:
    """
    Ejecuta la inferencia neuronal MERT-v1-330M en GPU CUDA (FP16/Tensor Cores)
    extrayendo la representación armónica y tímbrica (1024D).
    """
    status = ensure_mert_model_loaded()
    if not status["loaded"] or _MERT_STATE["model"] is None or _MERT_STATE["processor"] is None:
        if fallback_embedding is not None:
            reps = int(np.ceil(MERT_EMBEDDING_DIM / max(1, len(fallback_embedding))))
            return (np.tile(fallback_embedding, reps)[:MERT_EMBEDDING_DIM] * 0.25).tolist()
        return [0.0] * MERT_EMBEDDING_DIM

    try:
        import torch

        processor = _MERT_STATE["processor"]
        model = _MERT_STATE["model"]
        device = next(model.parameters()).device

        inputs = processor(
            chunks_24k,
            sampling_rate=MERT_SAMPLE_RATE,
            return_tensors="pt",
        )
        input_values = inputs["input_values"].to(device)

        use_amp = (device.type == "cuda")
        with _MERT_LOCK, torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(input_values, output_hidden_states=True)
            hidden_states = outputs.hidden_states
            # Capa 12 (armonía / pitch / acordes) y Capa 24 (timbre / estructura general)
            pool_12 = hidden_states[12].mean(dim=1).mean(dim=0).cpu().numpy()
            pool_24 = hidden_states[24].mean(dim=1).mean(dim=0).cpu().numpy()

            norm_12 = np.linalg.norm(pool_12)
            if norm_12 > 1e-8:
                layer_12 = pool_12 / norm_12
            else:
                layer_12 = pool_12

            norm_24 = np.linalg.norm(pool_24)
            if norm_24 > 1e-8:
                layer_24 = pool_24 / norm_24
            else:
                layer_24 = pool_24

            combined = 0.5 * layer_12 + 0.5 * layer_24
            norm_c = np.linalg.norm(combined)
            if norm_c > 1e-8:
                combined /= norm_c

            return [round(float(v), 6) for v in combined]

    except Exception as exc:
        if is_fatal_cuda_error(exc):
            raise CudaFatalHardwareError(f"Fallo crítico en GPU CUDA durante inferencia MERT: {exc}")
        _MERT_STATE["error"] = str(exc)
        if fallback_embedding is not None:
            reps = int(np.ceil(MERT_EMBEDDING_DIM / max(1, len(fallback_embedding))))
            return (np.tile(fallback_embedding, reps)[:MERT_EMBEDDING_DIM] * 0.25).tolist()
        return [0.0] * MERT_EMBEDDING_DIM


def compute_mert_embeddings_batched(
    batch_items: List[Tuple[List[np.ndarray], Optional[List[float]]]]
) -> List[List[float]]:
    """
    Ejecuta inferencia neuronal MERT agrupada por lotes (batching) en GPU CUDA para máxima velocidad.
    batch_items: lista de (chunks_24k, fallback_embedding) por canción.
    """
    if not batch_items:
        return []

    if len(batch_items) == 1:
        single = compute_mert_embedding_from_chunks(
            chunks_24k=batch_items[0][0],
            fallback_embedding=batch_items[0][1],
        )
        return [single]

    status = ensure_mert_model_loaded()
    if not status["loaded"] or _MERT_STATE["model"] is None or _MERT_STATE["processor"] is None:
        return [
            compute_mert_embedding_from_chunks(item[0], item[1])
            for item in batch_items
        ]

    try:
        import torch

        processor = _MERT_STATE["processor"]
        model = _MERT_STATE["model"]
        device = next(model.parameters()).device

        flat_chunks: List[np.ndarray] = []
        track_slices: List[Tuple[int, int]] = []
        curr = 0
        for chunks, _ in batch_items:
            n_ch = len(chunks)
            flat_chunks.extend(chunks)
            track_slices.append((curr, curr + n_ch))
            curr += n_ch

        inputs = processor(
            flat_chunks,
            sampling_rate=MERT_SAMPLE_RATE,
            return_tensors="pt",
        )
        input_values = inputs["input_values"].to(device)

        use_amp = (device.type == "cuda")
        with _MERT_LOCK, torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(input_values, output_hidden_states=True)
            hidden_states = outputs.hidden_states
            t_pool_12 = hidden_states[12].mean(dim=1)
            t_pool_24 = hidden_states[24].mean(dim=1)

            results: List[List[float]] = []
            for st, en in track_slices:
                l12 = t_pool_12[st:en].mean(dim=0, keepdim=True)
                l24 = t_pool_24[st:en].mean(dim=0, keepdim=True)
                l12 = torch.nn.functional.normalize(l12.float(), p=2, dim=-1, eps=1e-8)
                l24 = torch.nn.functional.normalize(l24.float(), p=2, dim=-1, eps=1e-8)
                comb = 0.5 * l12 + 0.5 * l24
                comb = torch.nn.functional.normalize(comb, p=2, dim=-1, eps=1e-8).squeeze(0)
                results.append([round(float(v), 6) for v in comb.cpu().numpy().tolist()])

        return results

    except Exception as exc:
        if is_fatal_cuda_error(exc):
            raise CudaFatalHardwareError(f"Fallo crítico en GPU CUDA durante inferencia MERT: {exc}")
        _MERT_STATE["error"] = str(exc)
        return [
            compute_mert_embedding_from_chunks(item[0], item[1])
            for item in batch_items
        ]


def analyze_audio_file(
    file_path_str: str,
    preset: str = "DEEP",
    defer_clap_gpu: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, Dict[str, float]], List[float], List[float]]:
    """
    Ejecuta el pipeline DSP sobre un archivo de audio (.flac, .wav, .mp3) según el preset:
    - FAST (Nivel 1): Dominio temporal + Metadatos (ventana central de 45s a 16 kHz).
    - DEEP (Nivel 3): Dominio espectral completo + 20 MFCCs + HPSS + ratio ultrasónico + CLAP (512D) + MERT (1024D) en GPU CUDA.
    """
    res = analyze_audio_file_cpu_stage(file_path_str, preset, defer_clap_gpu=defer_clap_gpu)
    return (
        res["metadata"],
        res["scalar_metrics"],
        res["stats_metrics"],
        res["deep_embedding"],
        res.get("mert_embedding", []),
    )


def analyze_audio_file_cpu_stage(
    file_path_str: str,
    preset: str = "DEEP",
    defer_clap_gpu: bool = True,
    defer_hpss_gpu: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Ejecuta toda la carga pesada de CPU (decodificación, filtrado Butterworth, STFT, BPM,
    20 MFCCs, separación armónica/percusiva HPSS y remuestreo polifásico a 48 kHz) dentro de
    un proceso worker aislado (ProcessPoolExecutor) libre del GIL de Python.
    Si defer_clap_gpu=True en modo DEEP, devuelve las ventanas de 48 kHz listas para que el
    proceso principal ejecute la inferencia LAION-CLAP sobre la única instancia en VRAM.
    """
    import librosa

    file_path = Path(file_path_str)
    preset_upper = preset.upper()
    preset_rank = PRESET_QUALITY_RANK[preset_upper]
    cfg = PRESET_CONFIGS[preset_upper]
    target_sr: int = cfg["sample_rate"]
    window_dur = cfg["window_duration_sec"]

    metadata = extract_file_metadata(file_path)
    header_dur = float(metadata.get("duration_header_sec") or 0.0)

    offset = 0.0
    duration_to_load = None
    if window_dur is not None and header_dur > window_dur * 1.3:
        offset = max(0.0, (header_dur - window_dur) * 0.5)
        duration_to_load = float(window_dur)
    elif window_dur is None and header_dur > 900.0:
        # Límite de seguridad para pistas colosales (> 15 min, p. ej. Funeral Doom de 83 min o directos):
        # Mantiene hasta 15 min íntegros (39M muestras) para evitar desbordamientos de RAM (ArrayMemoryError)
        # y bucles de horas en beat tracking dinámico, conservando la duración real en los metadatos.
        offset = max(0.0, (header_dur - 900.0) * 0.3)
        duration_to_load = 900.0

    y, sr = load_audio_file_fast(
        file_path=file_path,
        target_sr=target_sr,
        offset=offset,
        duration=duration_to_load,
    )

    if y.size == 0:
        raise ValueError(f"El archivo de audio '{file_path.name}' está vacío o no contiene muestras PCM.")

    num_samples = int(len(y))
    decoded_duration_sec = max(1.0, float(num_samples / sr))
    actual_duration = header_dur if header_dur > 0 else float(num_samples / sr)

    scalar_metrics: Dict[str, float] = {
        "duration_sec": float(round(actual_duration, 3)),
    }
    stats_metrics: Dict[str, Dict[str, float]] = {}
    deep_embedding: List[float] = []

    # -------------------------------------------------------------------------
    # PRESET 1 (FAST) - Dominio Temporal (común a FAST y DEEP)
    # -------------------------------------------------------------------------
    hop_length = 512
    rms_frames = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    zcr_frames = librosa.feature.zero_crossing_rate(y=y, hop_length=hop_length)[0]

    rms_stats = compute_window_statistics(rms_frames)
    zcr_stats = compute_window_statistics(zcr_frames)
    del rms_frames, zcr_frames
    stats_metrics["rms_energy"] = rms_stats
    stats_metrics["zero_crossing_rate"] = zcr_stats

    peak_amp = float(np.max(np.abs(y))) + 1e-9
    mean_sq = float(np.mean(np.square(y), dtype=np.float64))
    rms_global = float(np.sqrt(mean_sq)) + 1e-9
    crest_factor_db = float(20.0 * np.log10(peak_amp / rms_global))
    lufs_approx = float(-0.691 + 10.0 * np.log10(mean_sq + 1e-10))
    dynamic_range_db = float(20.0 * np.log10((rms_stats["p90"] + 1e-6) / (rms_stats["p10"] + 1e-6)))

    scalar_metrics.update(
        {
            "rms_energy_mean": rms_stats["mean"],
            "rms_energy_std": rms_stats["std"],
            "rms_energy_p90_p10_spread": rms_stats["p90"] - rms_stats["p10"],
            "zero_crossing_rate_mean": zcr_stats["mean"],
            "zero_crossing_rate_std": zcr_stats["std"],
            "crest_factor_db": round(crest_factor_db, 4),
            "lufs_integrated_approx": round(lufs_approx, 4),
            "dynamic_range_db": round(dynamic_range_db, 4),
        }
    )

    # Valores coherentes para modo FAST (Nivel 1)
    scalar_metrics["is_live"] = 1.0 if metadata.get("is_live") else 0.0
    scalar_metrics["is_instrumental"] = 1.0 if metadata.get("is_instrumental") else 0.0
    scalar_metrics["vocal_score"] = 0.0 if metadata.get("is_instrumental") else 0.5
    scalar_metrics["vocal_presence_ratio"] = 0.0 if metadata.get("is_instrumental") else 0.5
    scalar_metrics["bpm"] = 120.0
    scalar_metrics["tonal_mode"] = 1.0
    scalar_metrics["key_pitch_class"] = 0.0
    scalar_metrics["camelot_number"] = 8.0
    scalar_metrics["camelot_letter"] = 1.0

    if preset_rank < 2:
        del y
        return {
            "file_path": file_path_str,
            "metadata": metadata,
            "scalar_metrics": scalar_metrics,
            "stats_metrics": stats_metrics,
            "deep_embedding": deep_embedding,
            "mert_embedding": [],
            "clap_payload": None,
        }

    # Modo DEEP: extraemos las ventanas de 48 kHz (CLAP) y 24 kHz (MERT) y medimos el ratio ultrasónico
    # ANTES de generar S_fair y S_fair_power, para poder liberar `y` y `S_full` de inmediato
    # y evitar que coexistan múltiples espectrogramas gigantes en la RAM del worker.
    freqs_1d = librosa.fft_frequencies(sr=sr, n_fft=2048).astype(np.float32)
    ultrasonic_ratio = 0.0

    chunks_48k, weights_np = _extract_multiwindow_chunks_48k(y, sr)
    chunks_24k = _extract_multiwindow_chunks_24k(y=None, sr=sr, precomputed_chunks_48k=chunks_48k)

    # Segmento a 22.05 kHz para Beat This! (Rotary Transformer) antes de liberar audio raw
    max_samples_src = int(round(BEAT_THIS_MAX_DURATION_SEC * sr))
    if len(y) > max_samples_src:
        mid_st = (len(y) - max_samples_src) // 2
        y_rhythm_src = y[mid_st : mid_st + max_samples_src]
    else:
        y_rhythm_src = y

    from scipy.signal import resample_poly
    y_beat_this_22k = resample_poly(y_rhythm_src, 1, 2).astype(np.float32)

    # Un único STFT de alta precisión para DEEP:
    S_full = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop_length, dtype=np.complex64))
    del y  # Liberar el audio PCM crudo inmediatamente

    ultra_mask = freqs_1d > FAIR_BAND_FMAX_HZ
    if np.any(ultra_mask):
        S_full_power = np.square(S_full)
        ultra_energy = float(np.sum(S_full_power[ultra_mask, :], dtype=np.float64))
        full_spec_energy = float(np.sum(S_full_power, dtype=np.float64)) + 1e-9
        ultrasonic_ratio = ultra_energy / full_spec_energy
        del S_full_power

    # Filtrado de banda justa exacto en el dominio frecuencial (H_mag * S_full)
    # Evita ejecutar sosfilt sobre millones de muestras y un segundo STFT de 44.1 kHz
    nyquist = 0.5 * sr
    if nyquist > FAIR_BAND_FMAX_HZ + 200.0:
        from scipy.signal import butter, sosfreqz
        sos = butter(6, FAIR_BAND_FMAX_HZ / nyquist, btype="lowpass", output="sos")
        _, h_resp = sosfreqz(sos, worN=freqs_1d, fs=sr)
        h_mag = np.abs(h_resp).astype(np.float32)
        S_fair = S_full * h_mag[:, None]
        del S_full
    else:
        S_fair = S_full
    S_fair_power = np.square(S_fair)

    # 20 Coeficientes Cepstrales en las Frecuencias de Mel (MFCCs 1..20)
    # Limitados a FAIR_BAND_FMAX_HZ (16 kHz) para equidad matemática entre MP3 y FLAC
    effective_fmax = min(FAIR_BAND_FMAX_HZ, 0.5 * sr)
    mel_spec = librosa.feature.melspectrogram(
        S=S_fair_power,
        sr=sr,
        n_fft=2048,
        hop_length=hop_length,
        n_mels=64,
        fmin=FAIR_BAND_FMIN_HZ,
        fmax=effective_fmax,
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    del mel_spec
    mfccs = librosa.feature.mfcc(S=mel_spec_db, sr=sr, n_mfcc=20)

    # Tonalidad / Chroma (12 semitonos) reutilizando S_fair_power y liberándolo al instante
    chroma = librosa.feature.chroma_stft(S=S_fair_power, sr=sr)
    del S_fair_power

    onset_env = librosa.onset.onset_strength(S=mel_spec_db, sr=sr, hop_length=hop_length)
    try:
        if len(onset_env) > 12000:
            tempo_arr, _ = librosa.beat.beat_track(
                onset_envelope=onset_env[::2],
                sr=sr / 2,
                hop_length=hop_length,
            )
        else:
            tempo_arr, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop_length)
        bpm = float(np.asarray(tempo_arr).ravel()[0]) if np.size(tempo_arr) > 0 else 120.0
    except Exception:
        bpm = 120.0

    # Cálculo matricial BLAS exacto de Centroide y Ancho de Banda Espectral (60x más rápido que el bucle por broadcasting)
    freqs_sq_1d = np.square(freqs_1d)
    col_sum = np.sum(S_fair, axis=0)
    inv_sum = np.where(col_sum > 1e-10, 1.0 / np.maximum(col_sum, 1e-10), 0.0)
    centroid_frames = (freqs_1d @ S_fair) * inv_sum
    bandwidth_frames = np.sqrt(np.maximum(0.0, (freqs_sq_1d @ S_fair) * inv_sum - np.square(centroid_frames)))
    rolloff_frames = librosa.feature.spectral_rolloff(
        S=S_fair, sr=sr, freq=freqs_1d[:, None], roll_percent=0.85
    )[0]
    flatness_frames = librosa.feature.spectral_flatness(S=S_fair)[0]

    for name, series in [
        ("spectral_centroid", centroid_frames),
        ("spectral_rolloff", rolloff_frames),
        ("spectral_bandwidth", bandwidth_frames),
        ("spectral_flatness", flatness_frames),
        ("onset_strength", onset_env),
    ]:
        st = compute_window_statistics(series)
        stats_metrics[name] = st
        scalar_metrics[f"{name}_mean"] = st["mean"]
        scalar_metrics[f"{name}_std"] = st["std"]
        scalar_metrics[f"{name}_median"] = st["median"]
        scalar_metrics[f"{name}_p10"] = st["p10"]
        scalar_metrics[f"{name}_p90"] = st["p90"]

    del centroid_frames, rolloff_frames, bandwidth_frames, flatness_frames

    chroma_means = np.mean(chroma, axis=1)
    root_idx, mode_name, key_name, camelot_code, key_corr = estimate_key_and_camelot(chroma_means)
    dominant_pitch_class = root_idx
    tonal_strength = float(np.max(chroma_means) / (np.mean(chroma_means) + 1e-8))

    metadata["musical_key"] = key_name
    metadata["camelot_code"] = camelot_code
    metadata["tonal_mode_name"] = mode_name

    scalar_metrics["bpm"] = round(bpm, 3)
    scalar_metrics["beat_stability"] = 0.5
    scalar_metrics["beats_per_bar"] = 4.0
    scalar_metrics["meter_complexity"] = 0.0
    scalar_metrics["bpm_neural"] = 0.0
    scalar_metrics["key_pitch_class"] = float(dominant_pitch_class)
    scalar_metrics["tonal_mode"] = 1.0 if mode_name == "Major" else 0.0
    scalar_metrics["key_correlation"] = round(key_corr, 4)
    scalar_metrics["tonal_strength"] = round(tonal_strength, 4)

    # Rueda de Camelot para DJ y Visualizador 3D (ROADMAP-006)
    camelot_num = float(camelot_code[:-1]) if (camelot_code and camelot_code[:-1].isdigit()) else 8.0
    camelot_is_major = 1.0 if (camelot_code and camelot_code.endswith("B")) else 0.0
    scalar_metrics["camelot_number"] = camelot_num
    scalar_metrics["camelot_letter"] = camelot_is_major

    # Detección Live (TASK-014)
    scalar_metrics["is_live"] = 1.0 if metadata.get("is_live") else 0.0

    # Detección Instrumental vs Vocal Espectral (TASK-009)
    if metadata.get("is_instrumental"):
        scalar_metrics["is_instrumental"] = 1.0
        scalar_metrics["vocal_score"] = 0.0
        scalar_metrics["vocal_presence_ratio"] = 0.0
    else:
        vocal_mask = (freqs_1d >= 300.0) & (freqs_1d <= 3400.0)
        if np.any(vocal_mask):
            voc_energy = float(np.sum(S_fair[vocal_mask, :]))
            tot_energy = float(np.sum(S_fair)) + 1e-9
            vocal_ratio = float(np.clip(voc_energy / tot_energy, 0.0, 1.0))
        else:
            vocal_ratio = 0.5
        v_score = float(np.clip(vocal_ratio * 1.5, 0.0, 1.0))
        scalar_metrics["vocal_presence_ratio"] = round(vocal_ratio, 4)
        scalar_metrics["vocal_score"] = round(v_score, 4)
        scalar_metrics["is_instrumental"] = 1.0 if v_score < 0.22 else 0.0

    for i in range(20):
        coeff_name = f"mfcc_{i + 1:02d}"
        coeff_stats = compute_window_statistics(mfccs[i])
        stats_metrics[coeff_name] = coeff_stats
        scalar_metrics[f"{coeff_name}_mean"] = coeff_stats["mean"]
        scalar_metrics[f"{coeff_name}_std"] = coeff_stats["std"]

    # -------------------------------------------------------------------------
    # PRESET 2 / 3 (DEEP) - HPSS Espectral Exacto + Energía Ultrasónica + GPU Embedding
    # -------------------------------------------------------------------------
    onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=hop_length)
    onset_density_per_sec = float(len(onset_frames) / decoded_duration_sec)

    fallback_emb = _compute_fallback_spectral_embedding(mel_spec_db, mfccs, chroma)
    del mel_spec_db, mfccs, chroma, onset_env

    if defer_clap_gpu:
        if defer_hpss_gpu is None:
            try:
                import torch

                gpu_avail = torch.cuda.is_available()
            except Exception:
                gpu_avail = False
        else:
            gpu_avail = bool(defer_hpss_gpu)

        if gpu_avail:
            # Si hay GPU disponible en el proceso principal, diferimos HPSS a la GPU (75 ms vs 9.100 ms en CPU)
            # Recortamos los bins >16.7 kHz que ya están atenuados a cero por la compensación de banda justa
            # reduciendo drásticamente el payload IPC de Windows y acelerando el unfold en VRAM
            max_fair_bin = min(S_fair.shape[0], int(np.searchsorted(freqs_1d, FAIR_BAND_FMAX_HZ)) + 32)
            S_fair_deferred = S_fair[:max_fair_bin, :]
            del S_fair
            scalar_metrics.update(
                {
                    "onset_density_per_sec": round(onset_density_per_sec, 4),
                    "ultrasonic_energy_ratio": round(ultrasonic_ratio, 6),
                }
            )
            return {
                "file_path": file_path_str,
                "metadata": metadata,
                "scalar_metrics": scalar_metrics,
                "stats_metrics": stats_metrics,
                "deep_embedding": [],
                "mert_embedding": [],
                "clap_payload": (chunks_48k, chunks_24k, weights_np, fallback_emb, S_fair_deferred, y_beat_this_22k),
            }

        harm_energy, perc_energy = compute_hpss_energies_exact(S_fair)
        del S_fair
        total_spec_energy = harm_energy + perc_energy + 1e-9
        scalar_metrics.update(
            {
                "harmonic_ratio": round(harm_energy / total_spec_energy, 5),
                "percussive_ratio": round(perc_energy / total_spec_energy, 5),
                "onset_density_per_sec": round(onset_density_per_sec, 4),
                "ultrasonic_energy_ratio": round(ultrasonic_ratio, 6),
            }
        )
        return {
            "file_path": file_path_str,
            "metadata": metadata,
            "scalar_metrics": scalar_metrics,
            "stats_metrics": stats_metrics,
            "deep_embedding": [],
            "mert_embedding": [],
            "clap_payload": (chunks_48k, chunks_24k, weights_np, fallback_emb, None, y_beat_this_22k),
        }

    harm_energy, perc_energy = compute_hpss_energies_exact(S_fair)
    del S_fair
    total_spec_energy = harm_energy + perc_energy + 1e-9
    scalar_metrics.update(
        {
            "harmonic_ratio": round(harm_energy / total_spec_energy, 5),
            "percussive_ratio": round(perc_energy / total_spec_energy, 5),
            "onset_density_per_sec": round(onset_density_per_sec, 4),
            "ultrasonic_energy_ratio": round(ultrasonic_ratio, 6),
        }
    )

    try:
        rhythm_res = compute_beat_this_metrics_batched([(y_beat_this_22k, bpm)])
        if rhythm_res:
            scalar_metrics.update(rhythm_res[0])
    except Exception:
        pass

    assert weights_np is not None
    deep_embedding, clap_temporal_var = compute_clap_embedding_from_chunks(
        chunks_48k=chunks_48k,
        weights_np=weights_np,
        fallback_embedding=fallback_emb,
    )
    mert_embedding = compute_mert_embedding_from_chunks(
        chunks_24k=chunks_24k,
        fallback_embedding=fallback_emb,
    )
    scalar_metrics["clap_temporal_variation"] = round(clap_temporal_var, 5)

    return {
        "file_path": file_path_str,
        "metadata": metadata,
        "scalar_metrics": scalar_metrics,
        "stats_metrics": stats_metrics,
        "deep_embedding": deep_embedding,
        "mert_embedding": mert_embedding,
        "clap_payload": None,
    }


def worker_analyze_single_cpu(
    file_path: str,
    preset: str,
    gpu_available: bool = False,
) -> Dict[str, Any]:
    """
    Punto de entrada ligero para ProcessPoolExecutor (ubicado en dsp_extractor para no
    instanciar AnalysisOrchestrator ni cargar PyTorch CUDA en cada subproceso worker).
    Recibe `gpu_available` desde el proceso principal para evitar `import torch` en los workers.
    """
    import gc

    is_deep = PRESET_QUALITY_RANK.get(preset.upper(), 1) >= 3
    res = analyze_audio_file_cpu_stage(
        file_path_str=file_path,
        preset=preset,
        defer_clap_gpu=is_deep,
        defer_hpss_gpu=(gpu_available if is_deep else False),
    )
    if is_deep:
        gc.collect()
    return res
