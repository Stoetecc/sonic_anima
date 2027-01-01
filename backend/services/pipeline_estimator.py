"""Estimador predictivo de tiempos del pipeline basado en recuentos reales (BD + disco) y velocidades medidas."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import threading
import time
from typing import Any, Dict, List, Tuple

from config import PRESET_QUALITY_RANK
from database import (
    count_pipeline_workload,
    get_app_setting,
    get_canonical_folder_root,
    get_last_analyzed_folder,
    get_lyrics_library_summary,
    invalidate_disk_delta_cache,
    scan_folder_disk_delta,
    set_app_setting,
)

logger = logging.getLogger(__name__)

SETTING_KEY = "pipeline_throughput_v1"

DEFAULTS: Dict[str, float] = {
    "audio_FAST": 15.0,
    "audio_DEEP": 0.55,
    "audio_FAST_startup": 6.0,
    "audio_DEEP_startup": 65.0,
    "enrichment": 0.60,
    "lyrics_capture": 2.2,
    "lyrics_llm": 0.08,
    "lyrics_clustering": 18.0,
    "album_llm": 0.04,
    "scan": 2500.0,
    "projections_base": 1.2,
    "projections_sweep": 3.2,
    "lastfm_sync": 15.0,
    "plex_sync": 12.0,
}

RATE_KEYS = {
    "audio_FAST",
    "audio_DEEP",
    "enrichment",
    "lyrics_capture",
    "lyrics_llm",
    "album_llm",
    "scan",
}

# Umbrales mínimos (items, segundos) adaptados a la escala real de cada fase
# para no descartar ejecuciones incrementales (ej. 1-15 álbumes o scans rápidos < 5s).
RATE_MIN_THRESHOLDS: Dict[str, Tuple[int, float]] = {
    "scan": (100, 0.25),
    "audio_FAST": (5, 1.0),
    "audio_DEEP": (3, 3.0),
    "enrichment": (4, 2.0),
    "lyrics_capture": (5, 1.5),
    "lyrics_llm": (2, 3.0),
    "album_llm": (1, 2.0),
}

NORM_KEYS = {"projections_base", "projections_sweep"}
FIXED_KEYS = {
    "lastfm_sync",
    "plex_sync",
    "audio_FAST_startup",
    "audio_DEEP_startup",
    "lyrics_clustering",
}

_EMA_ALPHA = 0.35
_CACHE_TTL_SEC = 30.0
_lock = threading.Lock()
_cached_metrics: Dict[str, Dict[str, Any]] | None = None
_cached_at: float = 0.0


def invalidate_cache() -> None:
    """Invalida la caché en memoria de métricas medidas y del delta en disco."""
    global _cached_metrics, _cached_at
    with _lock:
        _cached_metrics = None
        _cached_at = 0.0
    try:
        invalidate_disk_delta_cache()
    except Exception:
        pass


def _load() -> Dict[str, Dict[str, Any]]:
    global _cached_metrics, _cached_at
    now = time.time()
    with _lock:
        if _cached_metrics is not None and (now - _cached_at) < _CACHE_TTL_SEC:
            return dict(_cached_metrics)

    parsed: Dict[str, Dict[str, Any]] = {}
    try:
        raw = get_app_setting(SETTING_KEY, "")
        if raw:
            data = json.loads(raw)
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(v, dict) and "value" in v:
                        parsed[str(k)] = {
                            "value": float(v["value"]),
                            "samples": int(v.get("samples", 0) or 0),
                            "updated_at": str(v.get("updated_at") or ""),
                        }
    except Exception as exc:
        logger.warning("No se pudo leer %s de app_settings: %s", SETTING_KEY, exc)

    with _lock:
        _cached_metrics = parsed
        _cached_at = time.time()
        return dict(parsed)


def get_metric(key: str) -> Tuple[float, str, int]:
    """Devuelve (valor, fuente ['measured'|'default'], muestras) para una métrica."""
    data = _load()
    entry = data.get(key)
    if entry and int(entry.get("samples", 0)) >= 1 and float(entry.get("value", 0.0)) > 0.0:
        return float(entry["value"]), "measured", int(entry["samples"])
    return float(DEFAULTS.get(key, 1.0)), "default", 0


def _update(key: str, value: float, *, harmonic: bool = False) -> None:
    """
    Actualiza con EMA una métrica persistida.
    Para tasas (items/s), `harmonic=True` aplica EMA sobre `segundos/item` (1/rate),
    evitando el sesgo sistemático a la baja (desigualdad de Jensen) cuando se alternan
    lotes con aciertos de caché rápidos y lotes con coste real completo.
    """
    if value <= 0.0:
        return
    try:
        with _lock:
            global _cached_metrics, _cached_at
            data: Dict[str, Any] = {}
            try:
                raw = get_app_setting(SETTING_KEY, "")
                if raw:
                    loaded = json.loads(raw)
                    if isinstance(loaded, dict):
                        data = loaded
            except Exception:
                data = {}

            prev = data.get(key)
            now_iso = datetime.now(timezone.utc).isoformat()
            if isinstance(prev, dict) and int(prev.get("samples", 0) or 0) >= 1 and float(prev.get("value", 0.0)) > 0.0:
                old_val = float(prev["value"])
                if harmonic:
                    old_cost = 1.0 / old_val
                    new_cost = 1.0 / float(value)
                    blended_cost = _EMA_ALPHA * new_cost + (1.0 - _EMA_ALPHA) * old_cost
                    new_val = 1.0 / max(1e-9, blended_cost)
                else:
                    new_val = _EMA_ALPHA * float(value) + (1.0 - _EMA_ALPHA) * old_val
                samples = int(prev["samples"]) + 1
            else:
                new_val = float(value)
                samples = 1

            data[key] = {
                "value": round(new_val, 4),
                "samples": samples,
                "updated_at": now_iso,
            }
            set_app_setting(SETTING_KEY, json.dumps(data))
            _cached_metrics = None
            _cached_at = 0.0
    except Exception as exc:
        logger.warning("No se pudo guardar muestra de velocidad (%s): %s", key, exc)


def record_rate_sample(key: str, items: int, seconds: float) -> None:
    """Registra una muestra de rendimiento items/segundo usando EMA en espacio seg/item."""
    try:
        if key not in RATE_KEYS:
            return
        min_items, min_secs = RATE_MIN_THRESHOLDS.get(key, (5, 2.0))
        if int(items) < min_items or float(seconds) < min_secs:
            return
        _update(key, float(items) / float(seconds), harmonic=True)
    except Exception as exc:
        logger.warning("Error registrando muestra de tasa (%s): %s", key, exc)


def record_norm_sample(key: str, seconds: float, tracks: int) -> None:
    """Registra una muestra normalizada a segundos por cada 1000 pistas."""
    try:
        if key not in NORM_KEYS:
            return
        if float(seconds) < 6.0 or int(tracks) < 500:
            return
        _update(key, float(seconds) / (float(tracks) / 1000.0), harmonic=False)
    except Exception as exc:
        logger.warning("Error registrando muestra normalizada (%s): %s", key, exc)


def record_fixed_sample(key: str, seconds: float) -> None:
    """Registra una muestra de duración fija en segundos."""
    try:
        if key not in FIXED_KEYS:
            return
        if float(seconds) < 1.0:
            return
        _update(key, float(seconds), harmonic=False)
    except Exception as exc:
        logger.warning("Error registrando muestra fija (%s): %s", key, exc)


def _is_lastfm_configured() -> bool:
    try:
        from services.lastfm_scrobble_service import lastfm_scrobble_service

        return bool(lastfm_scrobble_service.is_scrobble_source_configured())
    except Exception:
        return False


def _is_plex_configured() -> bool:
    try:
        from services.plex_rating_service import plex_rating_service

        return bool(plex_rating_service.is_configured())
    except Exception:
        return False


def _inspect_3d_cache(full_constellation_sweep: bool) -> Dict[str, Any]:
    try:
        from services.precompute_engine import inspect_projection_cache_state

        return inspect_projection_cache_state(full_constellation_sweep=full_constellation_sweep)
    except Exception:
        return {
            "has_tracks": True,
            "proj_ready": True,
            "constel_ready": True,
            "sweep_pct": 100.0,
        }


def estimate_audio_phase_seconds(preset_norm: str, items: int) -> Tuple[float, float, str, int]:
    """
    Calcula (segundos_totales, tasa_display, fuente, muestras) para análisis de audio,
    incluyendo el coste fijo de arranque en frío (carga de modelos MERT/CLAP/BeatThis! en GPU
    y creación del pool multiproceso en Windows).
    """
    audio_rate, audio_src, audio_samples = get_metric(f"audio_{preset_norm}")
    if items <= 0:
        return 0.0, audio_rate, audio_src, audio_samples

    startup_sec, startup_src, _ = get_metric(f"audio_{preset_norm}_startup")
    if startup_src == "measured":
        # `audio_rate` ya corresponde a velocidad sostenida tras el arranque
        secs = startup_sec + (float(items) / max(0.01, audio_rate))
    elif audio_src == "measured":
        # Compatibilidad con muestras heredadas que mezclaban arranque + régimen estacionario:
        # garantizar suelo de arranque en lotes pequeños sin duplicarlo en lotes grandes.
        blended_secs = float(items) / max(0.01, audio_rate)
        steady_floor_rate = max(audio_rate, float(DEFAULTS.get(f"audio_{preset_norm}", audio_rate)))
        startup_floor_secs = startup_sec + (float(items) / max(0.01, steady_floor_rate))
        secs = max(blended_secs, startup_floor_secs)
    else:
        secs = startup_sec + (float(items) / max(0.01, audio_rate))

    return round(secs, 1), audio_rate, audio_src, audio_samples


def build_pipeline_estimate(
    folder_path: str = "",
    preset: str = "DEEP",
    policy: str = "UPGRADE_QUALITY",
    include_enrichment: bool = True,
    include_lastfm_sync: bool = True,
    include_plex_sync: bool = True,
    include_projections: bool = True,
    full_constellation_sweep: bool = False,
    include_lyrics_rag: bool = False,
    include_lyrics_llm: bool = True,
) -> Dict[str, Any]:
    """Calcula la estimación desglosada de tiempo del pipeline combinando BD + delta real en disco."""
    preset_norm = str(preset or "DEEP").upper()
    if preset_norm not in PRESET_QUALITY_RANK:
        preset_norm = "DEEP"

    clean_folder = (folder_path or "").strip()
    folder = get_canonical_folder_root(clean_folder) if clean_folder else (get_last_analyzed_folder() or "")

    wl = count_pipeline_workload(folder, PRESET_QUALITY_RANK[preset_norm], policy)
    delta = scan_folder_disk_delta(folder) if folder else {
        "disk_scanned": False,
        "disk_total_files": 0,
        "disk_new_files": 0,
        "disk_missing_files": 0,
        "disk_missing_completed": 0,
        "disk_new_album_dirs": 0,
    }
    disk_scanned = bool(delta.get("disk_scanned", False))
    disk_new = int(delta.get("disk_new_files", 0) or 0) if disk_scanned else 0
    disk_missing_completed = int(delta.get("disk_missing_completed", 0) or 0) if disk_scanned else 0
    disk_new_albums = int(delta.get("disk_new_album_dirs", 0) or 0) if disk_scanned else 0

    try:
        lyr = get_lyrics_library_summary() or {}
    except Exception:
        lyr = {}

    phases: List[Dict[str, Any]] = []

    # 1. Escaneo de carpeta + registro SQLite
    scan_rate, scan_src, scan_samples = get_metric("scan")
    scan_items = (
        int(delta.get("disk_total_files", 0) or 0)
        if disk_scanned
        else int(wl.get("folder_total", 0) or 0)
    )
    if scan_items > 0:
        base_scan = scan_items / max(1.0, scan_rate)
        sqlite_upsert_floor = 1.5 if scan_items >= 1000 else 0.2
        scan_secs = round(max(sqlite_upsert_floor, base_scan) + (disk_new * 0.004), 1)
    else:
        scan_secs = 0.0
    phases.append(
        {
            "id": "scan",
            "label": "Escaneo de carpeta",
            "enabled": True,
            "items": scan_items,
            "unit": "archivos",
            "rate": round(scan_rate, 2),
            "seconds": scan_secs,
            "source": scan_src,
            "samples": scan_samples,
            "skipped_reason": None,
            "note": (f"{disk_new:,} nuevos en disco".replace(",", ".") if disk_new > 0 else None),
        }
    )

    # 2. Análisis de audio (incluye arranque de modelos GPU y pool multiproceso)
    audio_items = int(wl.get("audio_pending", 0) or 0) + disk_new
    audio_secs, audio_rate, audio_src, audio_samples = estimate_audio_phase_seconds(preset_norm, audio_items)
    audio_note = None
    if audio_items > 0 and preset_norm == "DEEP":
        audio_note = "Incluye carga de MERT + CLAP + Beat This! en GPU"
    phases.append(
        {
            "id": "audio",
            "label": f"Análisis de audio ({preset_norm})",
            "enabled": True,
            "items": audio_items,
            "unit": "pistas",
            "rate": round(audio_rate, 2),
            "seconds": audio_secs,
            "source": audio_src,
            "samples": audio_samples,
            "skipped_reason": None,
            "note": audio_note,
        }
    )

    # 3. Géneros y etiquetas online
    raw_enr_rate, enr_src, enr_samples = get_metric("enrichment")
    unenriched_db = int(wl.get("unenriched", 0) or 0)
    unenriched_count = unenriched_db + disk_new
    enr_items = unenriched_count if include_enrichment else 0
    # Para pistas nuevas sin caché de álbum previa, MusicBrainz impone 1 req/s estricto + fallback por pista
    # cuando un álbum no tiene tags en MB, por lo que una tasa medida en lotes cacheados (>1.1 t/s) subestima.
    eff_enr_rate = min(raw_enr_rate, 0.95) if disk_new > 0 else raw_enr_rate
    enr_secs = round(enr_items / max(0.05, eff_enr_rate), 1) if (include_enrichment and enr_items > 0) else 0.0
    phases.append(
        {
            "id": "enrichment",
            "label": "Géneros y etiquetas online",
            "enabled": bool(include_enrichment),
            "items": enr_items,
            "unit": "pistas",
            "rate": round(eff_enr_rate, 2),
            "seconds": enr_secs,
            "source": enr_src,
            "samples": enr_samples,
            "skipped_reason": None,
            "note": None,
        }
    )

    # 4. Scrobbles Last.fm
    lfm_val, lfm_src, lfm_samples = get_metric("lastfm_sync")
    lfm_skipped = None
    if include_lastfm_sync and not _is_lastfm_configured():
        lfm_secs = 0.0
        lfm_skipped = "Last.fm sin configurar · se omitirá"
    elif include_lastfm_sync:
        lfm_secs = round(lfm_val, 1)
    else:
        lfm_secs = 0.0
    phases.append(
        {
            "id": "lastfm_sync",
            "label": "Scrobbles Last.fm",
            "enabled": bool(include_lastfm_sync),
            "items": 0,
            "unit": None,
            "rate": None,
            "seconds": lfm_secs,
            "source": lfm_src,
            "samples": lfm_samples,
            "skipped_reason": lfm_skipped,
            "note": None,
        }
    )

    # 5. Estrellas Plex
    plex_val, plex_src, plex_samples = get_metric("plex_sync")
    plex_skipped = None
    if include_plex_sync and not _is_plex_configured():
        plex_secs = 0.0
        plex_skipped = "Plex sin configurar · se omitirá"
    elif include_plex_sync:
        plex_secs = round(plex_val, 1)
    else:
        plex_secs = 0.0
    phases.append(
        {
            "id": "plex_sync",
            "label": "Estrellas Plex",
            "enabled": bool(include_plex_sync),
            "items": 0,
            "unit": None,
            "rate": None,
            "seconds": plex_secs,
            "source": plex_src,
            "samples": plex_samples,
            "skipped_reason": plex_skipped,
            "note": None,
        }
    )

    # 6. Mapa 3D y Constelaciones
    new_unanalyzed = int(wl.get("new_unanalyzed", 0) or 0) + disk_new
    completed_total = max(0, int(wl.get("completed_total", 0) or 0) - disk_missing_completed)
    tracks_after = completed_total + new_unanalyzed
    proj_key = "projections_sweep" if full_constellation_sweep else "projections_base"
    proj_val, proj_src, proj_samples = get_metric(proj_key)
    proj_note = None
    if include_projections and tracks_after > 0:
        full_proj_secs = max(8.0, proj_val * (tracks_after / 1000.0))
        signature_will_change = (audio_items > 0) or (disk_missing_completed > 0)
        if not signature_will_change:
            cache_st = _inspect_3d_cache(full_constellation_sweep)
            if cache_st.get("proj_ready") and cache_st.get("constel_ready"):
                proj_secs = round(min(full_proj_secs, 3.0), 1)
                proj_note = "Caché 3D y constelaciones al día"
            elif cache_st.get("proj_ready") and not cache_st.get("constel_ready"):
                rem_frac = max(0.2, 1.0 - float(cache_st.get("sweep_pct", 0.0) or 0.0) / 100.0)
                proj_secs = round(max(6.0, full_proj_secs * 0.72 * rem_frac), 1)
                proj_note = "Proyección en caché · se calcularán constelaciones pendientes"
            else:
                proj_secs = round(full_proj_secs, 1)
        else:
            proj_secs = round(full_proj_secs, 1)
    else:
        proj_secs = 0.0
    phases.append(
        {
            "id": "projections",
            "label": "Mapa 3D y Constelaciones",
            "enabled": bool(include_projections),
            "items": tracks_after if include_projections else 0,
            "unit": "pistas",
            "rate": None,
            "seconds": proj_secs,
            "source": proj_src,
            "samples": proj_samples,
            "skipped_reason": None,
            "note": proj_note,
        }
    )

    # 7. Captura de letras
    cap_rate, cap_src, cap_samples = get_metric("lyrics_capture")
    capture_items = (
        int(lyr.get("lyrics_pending", 0) or 0) + new_unanalyzed
        if include_lyrics_rag
        else 0
    )
    cap_secs = round(capture_items / max(0.05, cap_rate), 1) if (include_lyrics_rag and capture_items > 0) else 0.0
    phases.append(
        {
            "id": "lyrics_capture",
            "label": "Captura de letras",
            "enabled": bool(include_lyrics_rag),
            "items": capture_items,
            "unit": "pistas",
            "rate": round(cap_rate, 2),
            "seconds": cap_secs,
            "source": cap_src,
            "samples": cap_samples,
            "skipped_reason": None,
            "note": None,
        }
    )

    # 8. Temas con IA (pistas + clustering Map-Reduce de sub-temas)
    llm_enabled = bool(include_lyrics_rag and include_lyrics_llm)
    llm_rate, llm_src, llm_samples = get_metric("lyrics_llm")
    cluster_secs_val, _, _ = get_metric("lyrics_clustering")
    l_found = int(lyr.get("lyrics_found", 0) or 0)
    l_not_found = int(lyr.get("lyrics_not_found", 0) or 0)
    l_inst = int(lyr.get("instrumental_tracks", 0) or 0)
    denom_all = l_found + l_not_found + l_inst
    hit_ratio = (l_found / denom_all) if denom_all > 0 else 0.65
    llm_items = (
        int(lyr.get("llm_pending", 0) or 0) + round(capture_items * hit_ratio)
        if llm_enabled
        else 0
    )
    llm_secs = (
        round((llm_items / max(0.005, llm_rate)) + cluster_secs_val, 1)
        if (llm_enabled and llm_items > 0)
        else 0.0
    )
    phases.append(
        {
            "id": "lyrics_llm",
            "label": "Temas con IA (pistas)",
            "enabled": llm_enabled,
            "items": llm_items,
            "unit": "pistas",
            "rate": round(llm_rate, 3),
            "seconds": llm_secs,
            "source": llm_src,
            "samples": llm_samples,
            "skipped_reason": None,
            "note": ("Incluye agrupación semántica de sub-temas" if llm_secs > 0 else None),
        }
    )

    # 9. Temas con IA (álbumes: ya elegibles + candidatos pendientes de captura en BD/disco)
    alb_rate, alb_src, alb_samples = get_metric("album_llm")
    albums_eligible = int(lyr.get("albums_eligible", 0) or 0)
    albums_analyzed = int(lyr.get("albums_analyzed", 0) or 0)
    ready_album_pending = max(0, albums_eligible - albums_analyzed)
    uncaptured_albums = int(wl.get("uncaptured_album_candidates", 0) or 0) + disk_new_albums
    tot_completed_lyr = int(lyr.get("total_completed_tracks", 0) or 0)
    inst_ratio = (l_inst / tot_completed_lyr) if tot_completed_lyr > 0 else 0.10
    album_vocal_ratio = max(0.55, min(0.95, 1.0 - inst_ratio))
    predicted_new_albums = round(uncaptured_albums * album_vocal_ratio) if capture_items > 0 else 0
    album_items = (ready_album_pending + predicted_new_albums) if llm_enabled else 0
    album_secs = round(album_items / max(0.005, alb_rate), 1) if (llm_enabled and album_items > 0) else 0.0
    phases.append(
        {
            "id": "album_llm",
            "label": "Temas con IA (álbumes)",
            "enabled": llm_enabled,
            "items": album_items,
            "unit": "álbumes",
            "rate": round(alb_rate, 3),
            "seconds": album_secs,
            "source": alb_src,
            "samples": alb_samples,
            "skipped_reason": None,
            "note": None,
        }
    )

    total_seconds = round(sum(float(p["seconds"]) for p in phases), 1)
    active_phases = [p for p in phases if float(p["seconds"]) > 0.0]

    if not active_phases:
        confidence = "initial"
    elif all(p["source"] == "measured" for p in active_phases):
        confidence = "measured"
    elif any(p["source"] == "measured" for p in active_phases):
        confidence = "partial"
    else:
        confidence = "initial"

    factors = {
        "measured": (0.85, 1.30),
        "partial": (0.75, 1.55),
        "initial": (0.60, 2.00),
    }
    low_f, high_f = factors[confidence]
    # Las consultas online (MusicBrainz 1 req/s + reintentos 503 / LRCLIB) tienen mayor variabilidad superior
    network_secs = enr_secs + cap_secs
    extra_network_headroom = network_secs * 0.65 if network_secs > 20.0 else 0.0

    if total_seconds <= 0.0:
        range_low = 0.0
        range_high = 0.0
    else:
        range_low = round(total_seconds * low_f, 1)
        range_high = round(total_seconds * high_f + extra_network_headroom, 1)

    nothing_to_do = (
        audio_items == 0
        and disk_missing_completed == 0
        and (not include_enrichment or unenriched_count == 0)
        and (not include_lyrics_rag or (capture_items == 0 and llm_items == 0 and album_items == 0))
    )

    audio_by_preset: Dict[str, Dict[str, Any]] = {}
    for p_name in ("FAST", "DEEP"):
        if p_name == preset_norm:
            p_wl = wl
        else:
            p_wl = count_pipeline_workload(folder, PRESET_QUALITY_RANK[p_name], policy)
        p_items = int(p_wl.get("audio_pending", 0) or 0) + disk_new
        p_secs, _, p_src, _ = estimate_audio_phase_seconds(p_name, p_items)
        audio_by_preset[p_name] = {
            "items": p_items,
            "seconds": p_secs,
            "source": p_src,
        }

    if disk_scanned:
        if disk_new > 0:
            note_text = (
                f"Detectados {disk_new:,} archivos nuevos en disco"
                + (f" (~{disk_new_albums} álbumes)" if disk_new_albums > 0 else "")
                + ", ya incluidos en el cálculo."
            ).replace(",", ".")
        else:
            note_text = "Carpeta verificada en disco: sin archivos nuevos pendientes de indexar."
    else:
        note_text = "Basado en pistas indexadas en SQLite (los archivos nuevos en disco se detectarán al escanear)."

    return {
        "folder_path": folder,
        "preset": preset_norm,
        "policy": policy,
        "phases": phases,
        "total_seconds": total_seconds,
        "range_low_seconds": range_low,
        "range_high_seconds": range_high,
        "confidence": confidence,
        "nothing_to_do": nothing_to_do,
        "audio_by_preset": audio_by_preset,
        "note": note_text,
    }
