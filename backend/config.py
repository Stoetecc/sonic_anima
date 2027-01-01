"""Configuración centralizada del backend de Análisis y Visualización Musical."""

import os
from pathlib import Path
from typing import Dict

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
DB_PATH = BACKEND_DIR / "music_library.db"
IPC_DB_PATH = BACKEND_DIR / "ipc_bus.db"


def _load_dotenv_file(dotenv_path: Path) -> None:
    """Carga variables desde un archivo .env sin sobrescribir variables ya presentes en el entorno."""
    if not dotenv_path.is_file():
        return
    try:
        content = dotenv_path.read_text(encoding="utf-8")
    except OSError:
        return
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        os.environ.setdefault(key, val)


def _load_dotenv_files() -> None:
    for candidate in (BASE_DIR / ".env", BACKEND_DIR / ".env"):
        _load_dotenv_file(candidate)


_load_dotenv_files()

# Token Bearer de solo lectura para la API de exportación (/api/export/v1/*)
EXPORT_API_TOKEN_ENV: str = "SONIC_ANIMA_EXPORT_TOKEN"


def get_export_api_token() -> str:
    """Devuelve el token Bearer configurado para /api/export/v1/* (vacío si está deshabilitado)."""
    return os.environ.get(EXPORT_API_TOKEN_ENV, "").strip()

SUPPORTED_EXTENSIONS = {".flac", ".wav", ".mp3"}

# Jerarquía numérica de calidad para la política UPGRADE_QUALITY
PRESET_QUALITY_RANK: Dict[str, int] = {
    "NONE": 0,
    "FAST": 1,
    "DEEP": 3,
}

# Normalización de banda de frecuencias para evitar el sesgo del filtro paso-bajo
# en archivos MP3 (~16 kHz) frente a archivos FLAC/WAV Hi-Res (44.1/96 kHz).
FAIR_BAND_FMIN_HZ: float = 20.0
FAIR_BAND_FMAX_HZ: float = 16000.0

# Modelo neuronal preentrenado por defecto para el Preset 3 (DEEP - TASK-004)
CLAP_MODEL_ID: str = "laion/larger_clap_music"
CLAP_FALLBACK_MODEL_ID: str = "laion/clap-htsat-unfused"
CLAP_SAMPLE_RATE: int = 48000
CLAP_WINDOW_SEC: float = 10.0
CLAP_NUM_WINDOWS: int = 4
CLAP_EMBEDDING_DIM: int = 512

# Modelo neuronal acústico musical MERT (Music Evaluation and Representation Transformer - TASK-023)
MERT_MODEL_ID: str = "m-a-p/MERT-v1-330M"
MERT_SAMPLE_RATE: int = 24000
MERT_WINDOW_SEC: float = 10.0
MERT_NUM_WINDOWS: int = 4
MERT_EMBEDDING_DIM: int = 1024

# Modelo neuronal Beat This! (Rotary Transformer Beat & Downbeat Tracking - ISMIR 2024)
BEAT_THIS_CHECKPOINT: str = "final0"
BEAT_THIS_SAMPLE_RATE: int = 22050
BEAT_THIS_MAX_DURATION_SEC: float = 240.0  # Pista íntegra hasta 4 min; ventanas al 20%, 50% y 80% si > 4 min

MODEL_CACHE_DIR = BACKEND_DIR / ".model_cache"
PROJECTION_CACHE_DIR = BACKEND_DIR / ".projection_cache"
WAVEFORM_CACHE_DIR = BACKEND_DIR / ".waveform_cache"
ARTWORK_CACHE_DIR = BACKEND_DIR / ".artwork_cache"
ARTWORK_SM_MAX_PX: int = 128
ARTWORK_MD_MAX_PX: int = 320
ARTWORK_SM_WEBP_QUALITY: int = 78
ARTWORK_MD_WEBP_QUALITY: int = 82

# URL pública opcional (p. ej. reverse proxy HTTPS), Plex y presets extra de endpoints LLM
PUBLIC_URL: str = os.getenv("SONIC_ANIMA_PUBLIC_URL", "").strip().rstrip("/")
DEFAULT_PLEX_SERVER_URL: str = os.getenv("PLEX_SERVER_URL", "http://127.0.0.1:32400").strip().rstrip("/")
EXTRA_LLM_ENDPOINTS_RAW: str = os.getenv("SONIC_ANIMA_EXTRA_LLM_ENDPOINTS", "").strip()


def get_extra_llm_endpoints() -> list[Dict[str, str]]:
    """Parsea SONIC_ANIMA_EXTRA_LLM_ENDPOINTS ('Etiqueta=http://host:puerto/v1,...')."""
    raw = os.getenv("SONIC_ANIMA_EXTRA_LLM_ENDPOINTS", EXTRA_LLM_ENDPOINTS_RAW).strip()
    if not raw:
        return []
    items: list[Dict[str, str]] = []
    seen_urls: set[str] = set()
    for entry in raw.replace(";", ",").split(","):
        part = entry.strip()
        if not part:
            continue
        if "=" in part:
            label, url = part.split("=", 1)
            label = label.strip()
            url = url.strip().rstrip("/")
        else:
            label = ""
            url = part.rstrip("/")
        if not url.lower().startswith(("http://", "https://")):
            continue
        key = url.lower()
        if key in seen_urls:
            continue
        seen_urls.add(key)
        items.append({"label": label or url, "url": url})
    return items


# Configuración para enriquecimiento online de metadatos (TASK-002)
MUSICBRAINZ_USER_AGENT: str = os.getenv(
    "MUSICBRAINZ_USER_AGENT",
    "SonicAnima/1.0 (https://github.com/Stoetecc/sonic_anima)",
)
MUSICBRAINZ_RATE_LIMIT_SEC: float = 1.0  # 1 req/s estricto para evitar bloqueos HTTP 429/503
LASTFM_API_KEY: str = os.getenv("LASTFM_API_KEY", "")  # Configurable vía ENV o SQLite app_settings
LASTFM_RATE_LIMIT_SEC: float = 0.25  # 4-5 req/s permitido por Last.fm
ENRICHMENT_CACHE_DIR = BACKEND_DIR / ".enrichment_cache"

# Integración opcional con Traza como fuente canónica de scrobbles y almacén compartido de features
TRAZA_API_URL: str = os.getenv("TRAZA_API_URL", "").strip().rstrip("/")
TRAZA_API_TOKEN: str = os.getenv("TRAZA_API_TOKEN", "").strip()

# Parámetros de los 2 Presets de Análisis Acústico (FAST y DEEP) con Predicciones de Rendimiento
PRESET_CONFIGS = {
    "FAST": {
        "name": "Rápido (Dominio Temporal + Metadatos)",
        "level": 1,
        "sample_rate": 16000,
        "window_duration_sec": 45.0,
        "predictions": {
            "sec_per_track_effective": 0.10,
            "sec_per_track_single_proc": 0.21,
            "speed_label": "~10 - 25 pistas/s",
            "per_track_display": "~0,04 - 0,10 s",
            "total_library_estimated": "~35 - 45 min",
            "pending_estimated": "~35 - 40 min",
            "hardware_setup": "CPU Multi-Core",
        },
        "description": (
            "Decodifica una ventana central de 45s en mono (16 kHz) en CPU multiproceso y lee etiquetas "
            "Vorbis/ID3 y parámetros técnicos (bitrate, sample rate, bit depth). Extrae duración real, "
            "energía RMS (Media, Std, Mediana, P10, P90 y dispersión P90-P10), rango dinámico (dB), "
            "Crest Factor, sonoridad integrada LUFS aprox. y tasa de cruces por cero (ZCR). "
            "Habilita en el Mapa 3D el modo 'Puro Acústico Clásico (DSP)' con métricas temporales."
        ),
    },
    "DEEP": {
        "name": "Profundo (HPSS + MERT 1024D + LAION-CLAP 512D en GPU CUDA)",
        "level": 3,
        "sample_rate": 44100,
        "window_duration_sec": None,  # Pista 100% completa a alta resolución (0% pérdida)
        "predictions": {
            "sec_per_track_effective": 0.45,
            "sec_per_track_single_proc": 1.15,
            "speed_label": "~2,2 pistas/s",
            "per_track_display": "~0,45 s",
            "total_library_estimated": "~3 h 10 min",
            "pending_estimated": "~2 h 55 min",
            "hardware_setup": "CPU Multi-Core + GPU CUDA (>= 8 GB VRAM)",
        },
        "description": (
            "Pipeline híbrido CPU + GPU 100% lossless (canción íntegra de principio a fin, ideal para Metal "
            "Progresivo y temas largos): (1) En CPU decodifica el 100% de la pista a 44.1 kHz, ejecuta un "
            "único STFT de alta precisión, calcula todo el análisis espectral/MFCC/BPM/Chroma y mide la "
            "Energía Ultrasónica (>16 kHz). (2) En GPU CUDA ejecuta de forma matemáticamente "
            "exacta la Separación Armónico/Percusiva (HPSS) y procesa las ventanas en MERT-v1-330M FP16 (1024D, "
            "capturando armonía, tonalidad, acordes y polifonía exacta) y LAION-CLAP Music FP16 (512D, semántica "
            "descriptiva) junto a la métrica de Evolución Semántica Temporal (`clap_temporal_variation`)."
        ),
    },
}
