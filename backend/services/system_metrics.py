"""Lectura ligera y cacheada de telemetría de hardware del servidor (CPU, RAM, VRAM y GPU)."""

from __future__ import annotations

import socket
import sys
import threading
import time
from typing import Any, Dict, Optional

import psutil

try:
    import pynvml  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - entorno sin nvidia-ml-py
    pynvml = None  # type: ignore[assignment]

CACHE_TTL_SEC = 0.75
_BYTES_PER_GB = 1024.0 ** 3

_cache_lock = threading.Lock()
_cached_metrics: Optional[Dict[str, Any]] = None
_cached_at_monotonic: float = 0.0

_nvml_lock = threading.Lock()
_nvml_initialized: Optional[bool] = None

# Cebar la lectura diferencial de CPU al cargar el módulo para evitar 0.0 inicial.
try:
    psutil.cpu_percent(interval=None)
except Exception:
    pass


def _ensure_nvml_initialized() -> bool:
    """Inicializa NVML una sola vez de forma perezosa y segura entre hilos."""
    global _nvml_initialized
    if pynvml is None:
        return False
    if _nvml_initialized is True:
        return True
    if _nvml_initialized is False:
        return False

    with _nvml_lock:
        if _nvml_initialized is not None:
            return bool(_nvml_initialized)
        try:
            pynvml.nvmlInit()
            _nvml_initialized = True
        except Exception:
            _nvml_initialized = False
        return bool(_nvml_initialized)


def _decode_nvml_name(raw_name: Any) -> str:
    if isinstance(raw_name, bytes):
        return raw_name.decode("utf-8", errors="replace").strip()
    return str(raw_name).strip()


def _read_gpu_metrics() -> Dict[str, Any]:
    """Lee métricas globales de la GPU NVIDIA (incluyendo VRAM usada por LM Studio u otros procesos)."""
    empty: Dict[str, Any] = {
        "gpu_available": False,
        "gpu_name": None,
        "gpu_util_pct": None,
        "vram_free_gb": None,
        "vram_total_gb": None,
        "vram_used_pct": None,
        "gpu_temp_c": None,
    }

    if _ensure_nvml_initialized() and pynvml is not None:
        try:
            count = pynvml.nvmlDeviceGetCount()
            if count > 0:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                name = _decode_nvml_name(pynvml.nvmlDeviceGetName(handle))

                total_bytes = float(mem.total)
                free_bytes = float(mem.free)
                used_bytes = float(mem.used)
                vram_used_pct = round((used_bytes / total_bytes) * 100.0, 1) if total_bytes > 0 else 0.0

                temp_c: Optional[int] = None
                try:
                    temp_c = int(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
                except Exception:
                    temp_c = None

                return {
                    "gpu_available": True,
                    "gpu_name": name,
                    "gpu_util_pct": round(float(util.gpu), 1),
                    "vram_free_gb": round(free_bytes / _BYTES_PER_GB, 2),
                    "vram_total_gb": round(total_bytes / _BYTES_PER_GB, 2),
                    "vram_used_pct": vram_used_pct,
                    "gpu_temp_c": temp_c,
                }
        except Exception:
            pass

    # Fallback sin importar torch si no está ya cargado en el proceso web.
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                free_b, total_b = torch_mod.cuda.mem_get_info(0)
                used_b = max(0, total_b - free_b)
                vram_used_pct = round((used_b / total_b) * 100.0, 1) if total_b > 0 else 0.0
                return {
                    "gpu_available": True,
                    "gpu_name": str(torch_mod.cuda.get_device_name(0)),
                    "gpu_util_pct": None,
                    "vram_free_gb": round(float(free_b) / _BYTES_PER_GB, 2),
                    "vram_total_gb": round(float(total_b) / _BYTES_PER_GB, 2),
                    "vram_used_pct": vram_used_pct,
                    "gpu_temp_c": None,
                }
        except Exception:
            pass

    return empty


def _collect_system_metrics() -> Dict[str, Any]:
    cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
    cpu_cores = psutil.cpu_count(logical=True)
    vm = psutil.virtual_memory()
    ram_free_gb = round(float(vm.available) / _BYTES_PER_GB, 2)
    ram_total_gb = round(float(vm.total) / _BYTES_PER_GB, 2)
    ram_used_pct = round(float(vm.percent), 1)

    gpu_info = _read_gpu_metrics()

    return {
        "hostname": socket.gethostname(),
        "timestamp": time.time(),
        "cpu_pct": cpu_pct,
        "cpu_cores": cpu_cores,
        "ram_free_gb": ram_free_gb,
        "ram_total_gb": ram_total_gb,
        "ram_used_pct": ram_used_pct,
        **gpu_info,
    }


def get_system_metrics(force_refresh: bool = False) -> Dict[str, Any]:
    """Devuelve métricas del servidor cacheadas brevemente (TTL 0.75s) para múltiples clientes."""
    global _cached_metrics, _cached_at_monotonic
    now_mono = time.monotonic()

    with _cache_lock:
        if (
            not force_refresh
            and _cached_metrics is not None
            and (now_mono - _cached_at_monotonic) < CACHE_TTL_SEC
        ):
            return dict(_cached_metrics)

    fresh = _collect_system_metrics()

    with _cache_lock:
        _cached_metrics = fresh
        _cached_at_monotonic = time.monotonic()
        return dict(_cached_metrics)
