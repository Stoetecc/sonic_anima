"""Orquestador Maestro del Pipeline Unificado de Procesamiento de Biblioteca.

Coordina de forma secuencial y transparente las 6 fases del pipeline:
  Fase 1: Escaneo y Registro I/O (Detección de archivos y hashes)
  Fase 2: Extracción Acústica DSP & Embeddings Neurales (16 hilos CPU + GPU)
  Fase 3: Enriquecimiento Online de Metadatos y Géneros (MusicBrainz + Last.fm a ~0.69 tracks/s)
  Fase 4: Reducción de Dimensionalidad y Proyecciones 3D (PCA, UMAP, t-SNE)
  Fase 5: Detección y Pre-cálculo de Constelaciones Sonoras (HDBSCAN P85, Cascos 3D y MST)
  Fase 6 (opcional): Base de Datos Temática de Letras, LM Studio / Ollama & Chatbot RAG

Garantiza que, al concluir el pipeline, la biblioteca sea 100% explorable en la Galaxia 3D
y/o consultable vía RAG sin que el usuario tenga que esperar por ningún cálculo adicional.
"""

from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

from database import (
    get_canonical_folder_root,
    get_completed_library_signature,
    get_last_analyzed_folder,
    get_lastfm_summary,
    get_library_summary_counts,
    get_lyrics_library_summary,
    get_plex_summary,
    get_recent_folders,
    recalculate_and_relink_lastfm_stats,
    recalculate_and_relink_plex_stats,
    set_app_setting,
)
from services.analysis_manager import analysis_orchestrator
from services.external_enrichment import (
    enrichment_orchestrator,
    external_enrichment_service,
)
from services.lastfm_scrobble_service import (
    lastfm_scrobble_service,
    lastfm_sync_orchestrator,
)
from services.lyrics_llm_service import (
    album_lyrics_llm_orchestrator,
    get_lyrics_settings,
    lyrics_llm_orchestrator,
    probe_local_llm_server,
)
from services.lyrics_service import lyrics_orchestrator
from services.plex_rating_service import (
    plex_rating_service,
    plex_sync_orchestrator,
)
from services.precompute_engine import precompute_manager
from services import pipeline_estimator

logger = logging.getLogger(__name__)

# Velocidades empíricas para la calculadora predictiva
ONLINE_METADATA_SPEED_TRACKS_PER_SEC = 0.69  # Medido por el usuario en red local
PRESET_SPEEDS_TRACKS_PER_SEC = {
    "FAST": 18.0,
    "DEEP": 3.5,
}


class PipelineMasterOrchestrator:
    """Orquestador maestro thread-safe para la ejecución continua del pipeline de procesamiento."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.state: str = "IDLE"  # IDLE, RUNNING, PAUSED, STOPPING, COMPLETED, ERROR
        self.folder_path: Optional[str] = None
        self.preset: str = "DEEP"
        self.include_enrichment: bool = True
        self.include_lastfm_sync: bool = True
        self.include_plex_sync: bool = True
        self.include_projections_and_constellations: bool = True
        self.full_constellation_sweep: bool = False
        self.include_lyrics_rag: bool = False
        self.include_lyrics_llm: bool = True
        self.policy: str = "UPGRADE_QUALITY"
        self.max_tracks: Optional[int] = None

        self.current_phase_index: int = 0
        self.current_phase_id: str = "idle"  # scanning, audio_analysis, enrichment, projections, constellations, lyrics_rag, completed
        self.overall_progress_pct: float = 0.0
        self._lyrics_substep: str = "idle"
        self._lyrics_note: str = ""

        self.start_time: Optional[float] = None
        self.elapsed_seconds: float = 0.0
        self.eta_seconds: Optional[float] = None
        self.speed_label: str = "--"
        self.last_error: Optional[str] = None
        self.current_item: Optional[Dict[str, Any]] = None

        self._stop_requested: bool = False
        self._pause_requested: bool = False
        self._pause_seen: bool = False
        self._worker_thread: Optional[threading.Thread] = None

        # Historial de fases y métricas
        self.phase_times: Dict[str, float] = {}
        self._initial_estimate_phases: Dict[str, Dict[str, Any]] = {}
        self._phase_started_at: Dict[str, float] = {}
        self._cached_idle_status: Optional[Dict[str, Any]] = None
        self._cached_idle_time: float = 0.0

    def get_status(self) -> Dict[str, Any]:
        """Devuelve el estado completo del pipeline maestro para el diagrama de flujo y telemetría."""
        with self._lock:
            now = time.time()
            if self.state in ("IDLE", "COMPLETED", "ERROR") and self._cached_idle_status is not None and (now - self._cached_idle_time) < 5.0:
                return self._cached_idle_status
            # Si estaba deteniéndose y los trabajadores ya no están activos, volver a IDLE
            if self.state == "STOPPING":
                worker_dead = self._worker_thread is None or not self._worker_thread.is_alive()
                lyrics_busy = (
                    lyrics_orchestrator.get_status().get("is_running")
                    or lyrics_llm_orchestrator.get_status().get("is_running")
                    or album_lyrics_llm_orchestrator.get_status().get("is_running")
                )
                sub_idle = (
                    not precompute_manager.is_active
                    and not getattr(analysis_orchestrator, "is_active", False)
                    and not getattr(enrichment_orchestrator, "is_active", False)
                    and not lyrics_busy
                )
                if worker_dead or sub_idle:
                    self.state = "IDLE"

            # Obtener estado de los sub-orquestadores
            audio_st = analysis_orchestrator.get_status()
            enrich_st = enrichment_orchestrator.get_status()
            precompute_st = precompute_manager.get_status()
            try:
                lyrics_summary = get_lyrics_library_summary()
            except Exception:
                lyrics_summary = {}
            lib_counts_raw = get_library_summary_counts()
            total_tracks = lib_counts_raw.get("total", 0) or lib_counts_raw.get("total_tracks", 0)
            completed_tracks = lib_counts_raw.get("completed", 0)
            fast_c = lib_counts_raw.get("preset_fast", 0) or lib_counts_raw.get("fast_count", 0)
            deep_c = lib_counts_raw.get("preset_deep", 0) or lib_counts_raw.get("deep_count", 0)
            pending_c = lib_counts_raw.get("pending", 0) or lib_counts_raw.get("unanalyzed_count", 0)
            err_c = lib_counts_raw.get("errors", 0) or lib_counts_raw.get("error_count", 0)
            art_total_c = int(lib_counts_raw.get("artwork_cached_total", 0) or 0)
            art_found_c = int(lib_counts_raw.get("artwork_cached_found", 0) or 0)
            art_none_c = int(lib_counts_raw.get("artwork_cached_none", 0) or 0)
            art_uniq_c = int(lib_counts_raw.get("artwork_unique", 0) or 0)

            lib_counts = {
                "total": total_tracks,
                "total_tracks": total_tracks,
                "completed": completed_tracks,
                "fast_count": fast_c,
                "deep_count": deep_c,
                "preset_fast": fast_c,
                "preset_deep": deep_c,
                "pending": pending_c,
                "unanalyzed_count": pending_c,
                "errors": err_c,
                "error_count": err_c,
                "artwork_cached_total": art_total_c,
                "artwork_cached_found": art_found_c,
                "artwork_cached_none": art_none_c,
                "artwork_unique": art_uniq_c,
            }

            # Calcular tiempos
            elapsed = 0.0
            if self.state in ("RUNNING", "PAUSED") and self.start_time:
                elapsed = round(time.time() - self.start_time, 1)
            elif self.state == "COMPLETED":
                elapsed = round(self.elapsed_seconds, 1)

            # Construir resumen de fases para los nodos del Flowchart
            phases_info = self._build_phases_info(audio_st, enrich_st, precompute_st, lib_counts, lyrics_summary)

            # Canción o elemento en curso
            current_track_info = self._resolve_current_item(audio_st, enrich_st, precompute_st)

            # Calcular progreso global unificado (0 - 100%)
            overall_pct = self._calculate_overall_progress(audio_st, enrich_st, precompute_st, lib_counts, phases_info)

            # Calcular ETA global
            eta_val = self._calculate_overall_eta(audio_st, enrich_st, precompute_st, lib_counts)

            res = {
                "state": self.state,
                "folder_path": get_canonical_folder_root(self.folder_path or audio_st.get("folder_path") or get_last_analyzed_folder() or ""),
                "preset": self.preset,
                "include_enrichment": self.include_enrichment,
                "include_lastfm_sync": self.include_lastfm_sync,
                "include_plex_sync": self.include_plex_sync,
                "include_projections_and_constellations": self.include_projections_and_constellations,
                "full_constellation_sweep": self.full_constellation_sweep,
                "include_lyrics_rag": self.include_lyrics_rag,
                "include_lyrics_llm": self.include_lyrics_llm,
                "current_phase_index": self.current_phase_index,
                "current_phase_id": self.current_phase_id,
                "overall_progress_pct": round(overall_pct, 1),
                "elapsed_seconds": elapsed,
                "eta_seconds": round(eta_val, 1) if eta_val is not None else None,
                "speed_label": self.speed_label,
                "last_error": self.last_error or audio_st.get("last_error") or enrich_st.get("last_error"),
                "phases": phases_info,
                "current_item": current_track_info,
                "recent_tracks": list(audio_st.get("recent_tracks", []))[:15],
                "library_counts": lib_counts,
                "lyrics_summary": lyrics_summary,
                "has_lastfm_key": bool(external_enrichment_service.get_lastfm_api_key()),
                "lastfm_username": lastfm_scrobble_service.get_username(),
                "is_plex_configured": plex_rating_service.is_configured(),
                "plex_source_mode": plex_rating_service.get_source_mode(),
            }
            if self.state in ("IDLE", "COMPLETED", "ERROR"):
                self._cached_idle_status = res
                self._cached_idle_time = now
            return res

    def _resolve_current_item(
        self,
        audio_st: Dict[str, Any],
        enrich_st: Dict[str, Any],
        precompute_st: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if self.current_phase_id == "audio_analysis":
            f_name = audio_st.get("current_file")
            recents = audio_st.get("recent_tracks", [])
            latest = recents[0] if recents else {}
            return {
                "phase": "audio_analysis",
                "title": latest.get("title") or f_name or "Analizando audio...",
                "artist": latest.get("artist") or "Extracción DSP/IA",
                "format": latest.get("format", ""),
                "bpm": latest.get("bpm"),
                "lufs": latest.get("rms_energy_mean"),
                "speed": audio_st.get("tracks_per_sec", 0.0),
            }
        elif self.current_phase_id == "enrichment":
            return {
                "phase": "enrichment",
                "title": enrich_st.get("current_track") or "Consultando MusicBrainz / Last.fm...",
                "artist": enrich_st.get("current_artist") or "Metadatos online",
                "album": enrich_st.get("current_album") or "",
                "cached_hits": enrich_st.get("cached_albums_hit", 0),
                "speed": enrich_st.get("tracks_per_sec", 0.0) or ONLINE_METADATA_SPEED_TRACKS_PER_SEC,
            }
        elif self.current_phase_id == "lastfm_sync":
            lfm_st = lastfm_sync_orchestrator.get_status()
            return {
                "phase": "lastfm_sync",
                "title": f"Sincronizando historial Last.fm ({lfm_st.get('phase', 'recent_tracks')})",
                "artist": f"@{lfm_st.get('username') or 'last.fm'} · Página {lfm_st.get('current_page', 0)}/{lfm_st.get('total_pages', 0)}",
                "detail": f"{lfm_st.get('scrobbles_inserted', 0)} nuevos scrobbles · {lfm_st.get('scrobbles_matched', 0)} vinculados",
                "speed": lfm_st.get("items_per_sec", 0.0),
            }
        elif self.current_phase_id == "plex_sync":
            px_st = plex_sync_orchestrator.get_status()
            return {
                "phase": "plex_sync",
                "title": f"Importando estrellas de Plex ({px_st.get('source_mode', 'api').upper()})",
                "artist": f"{px_st.get('tracks_scanned', 0)} pistas escaneadas",
                "detail": f"{px_st.get('rated_tracks_found', 0)} con estrellas · {px_st.get('tracks_matched', 0)} vinculadas",
            }
        elif self.current_phase_id in ("projections", "constellations"):
            cur_combo = precompute_st.get("current_combination") or {}
            algo = cur_combo.get("algorithm", "umap").upper()
            space = cur_combo.get("feature_space", "ultra_hybrid")
            if self.current_phase_id == "constellations":
                detail_msg = (
                    "Barrido escala HDBSCAN 3D (10..120 + Polvo)"
                    if self.full_constellation_sweep
                    else "HDBSCAN 3D + Cascos convexos P85 y puentes MST"
                )
            else:
                detail_msg = "Proyección UMAP 3D Ultra-Híbrida (GPU k-NN)"
            return {
                "phase": self.current_phase_id,
                "title": f"Generando {algo} 3D ({space})",
                "artist": f"Paso {precompute_st.get('current_index', 0)} / {precompute_st.get('total_combinations', 1)}",
                "detail": detail_msg,
            }
        elif self.current_phase_id == "lyrics_rag":
            if self._lyrics_substep == "capturing":
                cap_st = lyrics_orchestrator.get_status()
                return {
                    "phase": "lyrics_rag",
                    "title": cap_st.get("current_track") or "Capturando letras (.lrc / LRCLIB)...",
                    "artist": "Fase 6A · Captura de Letras",
                    "detail": (
                        f"{cap_st.get('processed', 0)}/{cap_st.get('total', 0)} pistas · "
                        f"{cap_st.get('found', 0)} encontradas ({cap_st.get('synced', 0)} .LRC)"
                    ),
                }
            if self._lyrics_substep == "llm_tracks":
                llm_st = lyrics_llm_orchestrator.get_status()
                model_lbl = llm_st.get("active_model") or "LM Studio / Ollama"
                return {
                    "phase": "lyrics_rag",
                    "title": llm_st.get("current_track") or "Extrayendo temas con LLM local...",
                    "artist": f"Fase 6B · {model_lbl}",
                    "detail": (
                        f"{llm_st.get('processed', 0)}/{llm_st.get('total', 0)} pistas · "
                        f"{llm_st.get('analyzed', 0)} analizadas"
                    ),
                }
            if self._lyrics_substep == "llm_albums":
                alb_st = album_lyrics_llm_orchestrator.get_status()
                model_lbl = alb_st.get("active_model") or "LLM"
                return {
                    "phase": "lyrics_rag",
                    "title": alb_st.get("current_album") or "Analizando álbumes conceptuales...",
                    "artist": f"Fase 6C · Álbumes ({model_lbl})",
                    "detail": (
                        f"{alb_st.get('processed', 0)}/{alb_st.get('total', 0)} álbumes · "
                        f"{alb_st.get('analyzed', 0)} analizados"
                    ),
                }
            return {
                "phase": "lyrics_rag",
                "title": "Base de Datos Temática de Letras & RAG",
                "artist": "Fase 6 · Letras, LLM & RAG",
                "detail": self._lyrics_note or "Preparando subtarea...",
            }
        return None

    def _build_phases_info(
        self,
        audio_st: Dict[str, Any],
        enrich_st: Dict[str, Any],
        precompute_st: Dict[str, Any],
        lib_counts: Dict[str, Any],
        lyrics_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        lyrics_summary = lyrics_summary or {}
        total_audio = audio_st.get("queued_for_job") or lib_counts.get("total_tracks", 0)
        proc_audio = audio_st.get("processed_in_job", 0)

        total_enrich = enrich_st.get("total_candidates", 0)
        proc_enrich = enrich_st.get("processed_tracks", 0)

        precomp_total = precompute_st.get("total_combinations", 1)
        precomp_done = precompute_st.get("completed_combinations", 0)

        # Estados de nodo: pending, running, completed, skipped
        def phase_state(phase_id: str) -> str:
            if self.state == "IDLE":
                return "pending"
            if self.state == "COMPLETED":
                if phase_id == "enrichment" and not self.include_enrichment:
                    return "skipped"
                if phase_id in ("projections", "constellations") and not self.include_projections_and_constellations:
                    return "skipped"
                if phase_id == "lyrics_rag" and not self.include_lyrics_rag:
                    return "skipped"
                return "completed"

            order = [
                "scanning",
                "audio_analysis",
                "enrichment",
                "lastfm_sync",
                "plex_sync",
                "projections",
                "constellations",
                "lyrics_rag",
            ]
            if phase_id == "enrichment" and not self.include_enrichment:
                return "skipped"
            if phase_id in ("projections", "constellations") and not self.include_projections_and_constellations:
                return "skipped"
            if phase_id == "lyrics_rag" and not self.include_lyrics_rag:
                return "skipped"

            cur_idx = order.index(self.current_phase_id) if self.current_phase_id in order else 0
            target_idx = order.index(phase_id) if phase_id in order else 0

            if target_idx < cur_idx:
                return "completed"
            elif target_idx == cur_idx:
                return "running" if self.state == "RUNNING" else "paused"
            else:
                return "pending"

        scan_done = phase_state("scanning") == "completed"
        audio_done = phase_state("audio_analysis") == "completed"
        enrich_done = phase_state("enrichment") == "completed"
        proj_done = phase_state("projections") == "completed"
        constel_done = phase_state("constellations") == "completed"
        lyrics_state = phase_state("lyrics_rag")
        lyrics_done = lyrics_state == "completed"

        lyrics_proc = int(lyrics_summary.get("lyrics_found", 0) or 0)
        lyrics_tot = int(lyrics_summary.get("total_completed_tracks", 0) or 0)
        lyrics_speed = 0.0
        lyrics_pct = 100.0 if lyrics_done else 0.0

        if lyrics_state in ("running", "paused"):
            if self._lyrics_substep == "capturing":
                cap_st = lyrics_orchestrator.get_status()
                c_proc = int(cap_st.get("processed", 0) or 0)
                c_tot = int(cap_st.get("total", 0) or 0)
                ratio = (c_proc / c_tot) if c_tot > 0 else 0.0
                lyrics_pct = (ratio * 30.0) if self.include_lyrics_llm else min(99.9, ratio * 100.0)
                lyrics_proc, lyrics_tot = c_proc, c_tot
                avg_q = cap_st.get("avg_query_seconds")
                if avg_q and avg_q > 0:
                    lyrics_speed = 1.0 / float(avg_q)
            elif self._lyrics_substep == "llm_tracks":
                llm_st = lyrics_llm_orchestrator.get_status()
                l_proc = int(llm_st.get("processed", 0) or 0)
                l_tot = int(llm_st.get("total", 0) or 0)
                ratio = (l_proc / l_tot) if l_tot > 0 else 0.0
                lyrics_pct = 30.0 + (ratio * 55.0)
                lyrics_proc, lyrics_tot = l_proc, l_tot
                avg_q = llm_st.get("avg_query_seconds")
                if avg_q and avg_q > 0:
                    lyrics_speed = 1.0 / float(avg_q)
            elif self._lyrics_substep == "llm_albums":
                alb_st = album_lyrics_llm_orchestrator.get_status()
                a_proc = int(alb_st.get("processed", 0) or 0)
                a_tot = int(alb_st.get("total", 0) or 0)
                ratio = (a_proc / a_tot) if a_tot > 0 else 0.0
                lyrics_pct = 85.0 + (ratio * 14.9)
                lyrics_proc, lyrics_tot = a_proc, a_tot
                avg_q = alb_st.get("avg_query_seconds")
                if avg_q and avg_q > 0:
                    lyrics_speed = 1.0 / float(avg_q)
            elif self._lyrics_substep == "llm_unavailable":
                lyrics_pct = 30.0
            elif self._lyrics_substep == "done":
                lyrics_pct = 100.0

        lyrics_pct = 100.0 if lyrics_done else round(min(99.9, max(0.0, lyrics_pct)), 1)

        if self._lyrics_substep == "capturing" and lyrics_state in ("running", "paused"):
            lyrics_subtitle = "Capturando .lrc / LRCLIB..."
        elif self._lyrics_substep == "llm_tracks" and lyrics_state in ("running", "paused"):
            lyrics_subtitle = "Extrayendo temas con LLM..."
        elif self._lyrics_substep == "llm_albums" and lyrics_state in ("running", "paused"):
            lyrics_subtitle = "Analizando álbumes IA..."
        elif self._lyrics_substep == "llm_unavailable":
            lyrics_subtitle = "LM Studio offline · solo letras"
        else:
            lyrics_subtitle = (
                "LRCLIB + LM Studio · Temas & RAG"
                if self.include_lyrics_llm
                else "Local (.lrc) + LRCLIB · FTS5"
            )

        return {
            "scanning": {
                "id": "scanning",
                "title": "1. Escaneo I/O",
                "subtitle": "Detección de archivos y hashes",
                "state": phase_state("scanning"),
                "processed": lib_counts.get("total_tracks", 0),
                "total": lib_counts.get("total_tracks", 0),
                "progress_pct": 100.0 if scan_done else (50.0 if phase_state("scanning") == "running" else 0.0),
            },
            "audio_analysis": {
                "id": "audio_analysis",
                "title": "2. Audio DSP & IA",
                "subtitle": f"Preset {self.preset} + Carátulas WebP",
                "state": phase_state("audio_analysis"),
                "processed": max(total_audio, proc_audio) if audio_done else proc_audio,
                "total": total_audio,
                "speed": audio_st.get("tracks_per_sec", 0.0),
                "progress_pct": 100.0 if audio_done else (round((proc_audio / max(1, total_audio)) * 100.0, 1) if total_audio > 0 else 0.0),
                "artwork_cached_total": lib_counts.get("artwork_cached_total", 0),
                "artwork_cached_found": lib_counts.get("artwork_cached_found", 0),
            },
            "enrichment": {
                "id": "enrichment",
                "title": "3. Tags Online",
                "subtitle": "MusicBrainz & Last.fm (0.69 t/s)",
                "state": phase_state("enrichment"),
                "processed": max(total_enrich, proc_enrich) if enrich_done else proc_enrich,
                "total": total_enrich,
                "speed": enrich_st.get("tracks_per_sec", 0.0) or ONLINE_METADATA_SPEED_TRACKS_PER_SEC,
                "progress_pct": 100.0 if enrich_done else (round((proc_enrich / max(1, total_enrich)) * 100.0, 1) if total_enrich > 0 else 0.0),
            },
            "projections": {
                "id": "projections",
                "title": "4. Mapa 3D",
                "subtitle": "UMAP 3D Ultra-Híbrido",
                "state": phase_state("projections"),
                "processed": precomp_total if proj_done else min(precomp_done, precomp_total),
                "total": precomp_total,
                "progress_pct": 100.0 if proj_done else round((precomp_done / max(1, precomp_total)) * 100.0, 1),
            },
            "constellations": {
                "id": "constellations",
                "title": "5. Constelaciones",
                "subtitle": "Barrido HDBSCAN 3D (46 var.)" if self.full_constellation_sweep else "HDBSCAN 3D, Cascos P85 & MST",
                "state": phase_state("constellations"),
                "processed": precomp_total if constel_done else precompute_st.get("constellations_cached_count", 0),
                "total": precomp_total,
                "progress_pct": 100.0 if constel_done else round((precompute_st.get("constellations_cached_count", 0) / max(1, precomp_total)) * 100.0, 1),
            },
            "lyrics_rag": {
                "id": "lyrics_rag",
                "title": "6. Letras & RAG",
                "subtitle": lyrics_subtitle,
                "state": lyrics_state,
                "processed": lyrics_proc,
                "total": lyrics_tot,
                "speed": round(lyrics_speed, 2) if lyrics_speed > 0 else 0.0,
                "progress_pct": lyrics_pct,
                "substep": self._lyrics_substep,
                "note": self._lyrics_note,
                "lyrics_found": int(lyrics_summary.get("lyrics_found", 0) or 0),
                "lyrics_synced": int(lyrics_summary.get("lyrics_synced", 0) or 0),
                "lyrics_pending": int(lyrics_summary.get("lyrics_pending", 0) or 0),
                "llm_analyzed": int(lyrics_summary.get("llm_analyzed", 0) or 0),
                "llm_pending": int(lyrics_summary.get("llm_pending", 0) or 0),
                "total_topics": int(lyrics_summary.get("total_topics", 0) or 0),
                "macro_themes_populated": int(lyrics_summary.get("macro_themes_populated", 0) or 0),
                "albums_analyzed": int(lyrics_summary.get("albums_analyzed", 0) or 0),
                "albums_eligible": int(lyrics_summary.get("albums_eligible", 0) or 0),
            },
        }

    def _calculate_overall_progress(
        self,
        audio_st: Dict[str, Any],
        enrich_st: Dict[str, Any],
        precompute_st: Dict[str, Any],
        lib_counts: Dict[str, Any],
        phases_info: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> float:
        if self.state == "COMPLETED":
            return 100.0
        if self.state == "IDLE":
            return 0.0

        est_map = self._initial_estimate_phases or {}
        if est_map:
            proj_est = float(est_map.get("projections", {}).get("seconds", 0.0) or 0.0)
            lyr_est = (
                float(est_map.get("lyrics_capture", {}).get("seconds", 0.0) or 0.0)
                + float(est_map.get("lyrics_llm", {}).get("seconds", 0.0) or 0.0)
                + float(est_map.get("album_llm", {}).get("seconds", 0.0) or 0.0)
            )
            weights: Dict[str, float] = {
                "scanning": max(2.0, float(est_map.get("scan", {}).get("seconds", 2.0) or 2.0)),
                "audio_analysis": max(4.0, float(est_map.get("audio", {}).get("seconds", 0.0) or 0.0)),
                "enrichment": max(3.0, float(est_map.get("enrichment", {}).get("seconds", 0.0) or 0.0))
                if self.include_enrichment
                else 0.0,
                "lastfm_sync": max(2.0, float(est_map.get("lastfm_sync", {}).get("seconds", 0.0) or 0.0))
                if self.include_lastfm_sync
                else 0.0,
                "plex_sync": max(2.0, float(est_map.get("plex_sync", {}).get("seconds", 0.0) or 0.0))
                if self.include_plex_sync
                else 0.0,
                "projections": max(3.0, proj_est * 0.35) if self.include_projections_and_constellations else 0.0,
                "constellations": max(3.0, proj_est * 0.65) if self.include_projections_and_constellations else 0.0,
                "lyrics_rag": max(4.0, lyr_est) if self.include_lyrics_rag else 0.0,
            }
        else:
            weights = {
                "scanning": 0.05,
                "audio_analysis": 0.45,
                "enrichment": 0.20 if self.include_enrichment else 0.0,
                "lastfm_sync": 0.03 if self.include_lastfm_sync else 0.0,
                "plex_sync": 0.03 if self.include_plex_sync else 0.0,
                "projections": 0.08 if self.include_projections_and_constellations else 0.0,
                "constellations": 0.12 if self.include_projections_and_constellations else 0.0,
                "lyrics_rag": 0.35 if self.include_lyrics_rag else 0.0,
            }

        # Normalizar pesos
        total_w = sum(weights.values())
        if total_w <= 0:
            return 0.0

        queued_audio = int(audio_st.get("queued_for_job", 0) or 0)
        est_audio_items = int(est_map.get("audio", {}).get("items", 0) or 0)
        total_audio = queued_audio if queued_audio > 0 else est_audio_items
        p_audio = (audio_st.get("processed_in_job", 0) / max(1, total_audio)) if total_audio > 0 else (
            0.0 if audio_st.get("state") in ("SCANNING", "RUNNING", "PAUSED") else 1.0
        )

        total_enrich = enrich_st.get("total_candidates", 0)
        p_enrich = (enrich_st.get("processed_tracks", 0) / max(1, total_enrich)) if total_enrich > 0 else 0.0

        precomp_total = precompute_st.get("total_combinations", 1)
        p_proj = (precompute_st.get("completed_combinations", 0) / max(1, precomp_total)) if precomp_total > 0 else 0.0
        p_constel = (precompute_st.get("constellations_cached_count", 0) / max(1, precomp_total)) if precomp_total > 0 else 0.0
        p_lyrics = float((phases_info or {}).get("lyrics_rag", {}).get("progress_pct", 0.0) or 0.0) / 100.0

        order = [
            "scanning",
            "audio_analysis",
            "enrichment",
            "lastfm_sync",
            "plex_sync",
            "projections",
            "constellations",
            "lyrics_rag",
        ]
        cur_idx = order.index(self.current_phase_id) if self.current_phase_id in order else 0

        acc = 0.0
        for idx, key in enumerate(order):
            w = weights.get(key, 0.0) / total_w
            if idx < cur_idx:
                acc += w * 100.0
            elif idx == cur_idx:
                if key == "scanning":
                    acc += w * 50.0
                elif key == "audio_analysis":
                    acc += w * (p_audio * 100.0)
                elif key == "enrichment":
                    acc += w * (p_enrich * 100.0)
                elif key in ("lastfm_sync", "plex_sync"):
                    pass
                elif key == "projections":
                    acc += w * (p_proj * 100.0)
                elif key == "constellations":
                    acc += w * (p_constel * 100.0)
                elif key == "lyrics_rag":
                    acc += w * (p_lyrics * 100.0)
        return min(99.9, max(0.0, acc))

    def _calculate_overall_eta(
        self,
        audio_st: Dict[str, Any],
        enrich_st: Dict[str, Any],
        precompute_st: Dict[str, Any],
        lib_counts: Dict[str, Any],
    ) -> Optional[float]:
        if self.state in ("COMPLETED", "IDLE"):
            return 0.0

        order = [
            "scanning",
            "audio_analysis",
            "enrichment",
            "lastfm_sync",
            "plex_sync",
            "projections",
            "constellations",
            "lyrics_rag",
        ]
        cur_idx = order.index(self.current_phase_id) if self.current_phase_id in order else 0
        est_map = self._initial_estimate_phases or {}
        now = time.time()
        eta_total = 0.0

        # 1. Escaneo
        if cur_idx == 0 or audio_st.get("state") == "SCANNING":
            scan_est = float(est_map.get("scan", {}).get("seconds", 3.0) or 3.0)
            scan_elapsed = max(0.0, now - (self.start_time or now))
            eta_total += max(0.5, scan_est - scan_elapsed)

        # 2. Audio DSP & IA (con arranque en frío separado de velocidad sostenida)
        if cur_idx <= 1:
            audio_state = str(audio_st.get("state") or "")
            queued = int(audio_st.get("queued_for_job", 0) or 0)
            done = int(audio_st.get("processed_in_job", 0) or 0)
            if audio_state == "SCANNING" or (cur_idx == 0 and queued == 0):
                eta_total += float(est_map.get("audio", {}).get("seconds", 0.0) or 0.0)
            elif queued > 0:
                rem = max(0, queued - done)
                steady_live = float(audio_st.get("steady_tracks_per_sec", 0.0) or 0.0)
                metric_rate = pipeline_estimator.get_metric(f"audio_{self.preset}")[0]
                if done == 0:
                    startup_est = pipeline_estimator.get_metric(f"audio_{self.preset}_startup")[0]
                    p_t0 = self._phase_started_at.get("audio_analysis", self.start_time or now)
                    startup_rem = max(2.0, startup_est - max(0.0, now - p_t0))
                    eta_total += startup_rem + (rem / max(0.05, metric_rate))
                elif steady_live > 0.0:
                    eff_rate = (0.75 * steady_live + 0.25 * metric_rate) if done < 15 else steady_live
                    eta_total += rem / max(0.05, eff_rate)
                else:
                    raw_speed = float(audio_st.get("tracks_per_sec", 0.0) or 0.0)
                    eff_rate = max(metric_rate * 0.5, raw_speed) if raw_speed > 0 else metric_rate
                    eta_total += rem / max(0.05, eff_rate)

        # 3. Enriquecimiento online
        if self.include_enrichment and cur_idx <= 2:
            if cur_idx == 2:
                tot_en = int(enrich_st.get("total_candidates", 0) or 0)
                done_en = int(enrich_st.get("processed_tracks", 0) or 0)
                rem_en = max(0, tot_en - done_en)
                live_en = float(enrich_st.get("tracks_per_sec", 0.0) or 0.0)
                metric_en = pipeline_estimator.get_metric("enrichment")[0]
                speed_en = live_en if (done_en >= 3 and live_en > 0.0) else metric_en
                eta_total += rem_en / max(0.03, speed_en)
            else:
                eta_total += float(est_map.get("enrichment", {}).get("seconds", 0.0) or 0.0)

        # 3B & 3C. Sincronización Last.fm y Plex
        if self.include_lastfm_sync and cur_idx <= 3:
            lfm_est = float(est_map.get("lastfm_sync", {}).get("seconds", 0.0) or 0.0)
            if cur_idx == 3:
                p_t0 = self._phase_started_at.get("lastfm_sync", now)
                eta_total += max(1.0, lfm_est - max(0.0, now - p_t0))
            else:
                eta_total += lfm_est

        if self.include_plex_sync and cur_idx <= 4:
            plex_est = float(est_map.get("plex_sync", {}).get("seconds", 0.0) or 0.0)
            if cur_idx == 4:
                p_t0 = self._phase_started_at.get("plex_sync", now)
                eta_total += max(1.0, plex_est - max(0.0, now - p_t0))
            else:
                eta_total += plex_est

        # 4 & 5. Mapa 3D y Constelaciones
        if self.include_projections_and_constellations and cur_idx <= 6:
            precomp_eta = precompute_st.get("eta_seconds")
            if cur_idx in (5, 6) and precomp_eta is not None and float(precomp_eta) > 0:
                eta_total += float(precomp_eta)
                if cur_idx == 5:
                    # Añadir coste pendiente de Fase 5 (constelaciones) tras terminar Fase 4 (UMAP)
                    proj_total_est = float(est_map.get("projections", {}).get("seconds", 0.0) or 0.0)
                    eta_total += proj_total_est * 0.65
            elif cur_idx < 5:
                proj_est = float(est_map.get("projections", {}).get("seconds", 0.0) or 0.0)
                if proj_est > 0:
                    eta_total += proj_est
                else:
                    tracks_count = int(lib_counts.get("total", 25000) or 25000)
                    proj_key = "projections_sweep" if self.full_constellation_sweep else "projections_base"
                    eta_total += pipeline_estimator.get_metric(proj_key)[0] * (tracks_count / 1000.0)

        # 6. Letras & RAG (Captura + LLM Pistas + Clustering + LLM Álbumes)
        if self.include_lyrics_rag and cur_idx <= 7:
            cap_est = float(est_map.get("lyrics_capture", {}).get("seconds", 0.0) or 0.0)
            llm_est = float(est_map.get("lyrics_llm", {}).get("seconds", 0.0) or 0.0) if self.include_lyrics_llm else 0.0
            alb_est = float(est_map.get("album_llm", {}).get("seconds", 0.0) or 0.0) if self.include_lyrics_llm else 0.0

            if cur_idx < 7:
                eta_total += cap_est + llm_est + alb_est
            else:
                if self._lyrics_substep in ("idle", "capturing"):
                    cap_live = lyrics_orchestrator.get_status().get("eta_seconds")
                    eta_total += float(cap_live) if (cap_live is not None and float(cap_live) >= 0) else cap_est
                    eta_total += llm_est + alb_est
                elif self._lyrics_substep == "llm_tracks":
                    llm_st = lyrics_llm_orchestrator.get_status()
                    llm_live = llm_st.get("eta_seconds")
                    if llm_st.get("phase") == "clustering":
                        eta_total += pipeline_estimator.get_metric("lyrics_clustering")[0] * 0.5
                    elif llm_live is not None and float(llm_live) > 0:
                        eta_total += float(llm_live) + pipeline_estimator.get_metric("lyrics_clustering")[0]
                    else:
                        eta_total += llm_est
                    eta_total += alb_est
                elif self._lyrics_substep == "llm_albums":
                    alb_live = album_lyrics_llm_orchestrator.get_status().get("eta_seconds")
                    eta_total += float(alb_live) if (alb_live is not None and float(alb_live) >= 0) else alb_est

        return eta_total if eta_total > 0 else None

    def start_pipeline(
        self,
        folder_path: str,
        preset: str = "DEEP",
        include_enrichment: bool = True,
        include_lastfm_sync: bool = True,
        include_plex_sync: bool = True,
        include_projections_and_constellations: bool = True,
        full_constellation_sweep: bool = False,
        include_lyrics_rag: bool = False,
        include_lyrics_llm: bool = True,
        policy: str = "UPGRADE_QUALITY",
        max_tracks: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Inicia el pipeline completo de principio a fin."""
        with self._lock:
            if self.state in ("RUNNING", "STOPPING"):
                raise RuntimeError("Ya hay un pipeline en ejecución. Detén o pausa el actual primero.")

            if self.state == "PAUSED":
                return self.resume_pipeline()

            target_dir = Path(folder_path).expanduser().resolve()
            if not target_dir.exists() or not target_dir.is_dir():
                raise ValueError(f"La carpeta especificada no existe o no es válida: {folder_path}")

            target_str = get_canonical_folder_root(str(target_dir))
            set_app_setting("last_folder_path", target_str)

            self.folder_path = target_str
            self.preset = preset.upper()
            self.include_enrichment = bool(include_enrichment)
            self.include_lastfm_sync = bool(include_lastfm_sync)
            self.include_plex_sync = bool(include_plex_sync)
            self.include_projections_and_constellations = bool(include_projections_and_constellations)
            self.full_constellation_sweep = bool(full_constellation_sweep)
            self.include_lyrics_rag = bool(include_lyrics_rag)
            self.include_lyrics_llm = bool(include_lyrics_llm)
            self.policy = policy
            self.max_tracks = max_tracks

            self.state = "RUNNING"
            self.current_phase_index = 0
            self.current_phase_id = "scanning"
            self.overall_progress_pct = 0.0
            self.start_time = time.time()
            self.elapsed_seconds = 0.0
            self.eta_seconds = None
            self.last_error = None
            self._lyrics_substep = "idle"
            self._lyrics_note = ""
            self._stop_requested = False
            self._pause_requested = False
            self._pause_seen = False
            self._phase_started_at = {"scanning": self.start_time}
            try:
                est_snap = pipeline_estimator.build_pipeline_estimate(
                    folder_path=target_str,
                    preset=self.preset,
                    policy=self.policy,
                    include_enrichment=self.include_enrichment,
                    include_lastfm_sync=self.include_lastfm_sync,
                    include_plex_sync=self.include_plex_sync,
                    include_projections=self.include_projections_and_constellations,
                    full_constellation_sweep=self.full_constellation_sweep,
                    include_lyrics_rag=self.include_lyrics_rag,
                    include_lyrics_llm=self.include_lyrics_llm,
                )
                self._initial_estimate_phases = {
                    str(p["id"]): dict(p) for p in est_snap.get("phases", []) if isinstance(p, dict) and "id" in p
                }
            except Exception:
                self._initial_estimate_phases = {}

        self._worker_thread = threading.Thread(
            target=self._run_pipeline_master_thread,
            daemon=True,
            name="PipelineMasterThread",
        )
        self._worker_thread.start()
        return self.get_status()

    def start_projections_only(
        self,
        force_refresh: bool = False,
        full_constellation_sweep: bool = False,
    ) -> Dict[str, Any]:
        """Permite regenerar de forma inmediata la Galaxia 3D y Constelaciones sin re-analizar audio."""
        with self._lock:
            if self.state == "RUNNING":
                raise RuntimeError("Hay un pipeline en ejecución.")

            self.state = "RUNNING"
            self.current_phase_index = 3
            self.current_phase_id = "projections"
            self.speed_label = "UMAP 3D Ultra-Híbrido (GPU k-NN)"
            self.include_enrichment = False
            self.include_projections_and_constellations = True
            self.full_constellation_sweep = bool(full_constellation_sweep)
            self.include_lyrics_rag = False
            self._lyrics_substep = "idle"
            self._lyrics_note = ""
            self.start_time = time.time()
            self._stop_requested = False
            self._pause_requested = False
            self._pause_seen = False

        def _projections_worker():
            try:
                # Fase 4: Galaxia 3D
                precompute_manager.start_precompute(
                    force_refresh=force_refresh,
                    include_constellations=False,
                )
                while precompute_manager.is_active:
                    time.sleep(1.0)
                    if self._stop_requested:
                        precompute_manager.cancel_precompute()
                        with self._lock:
                            self.state = "IDLE"
                        return

                # Fase 5: Constelaciones Sonoras
                if not self._stop_requested:
                    with self._lock:
                        self.current_phase_index = 4
                        self.current_phase_id = "constellations"
                        self.speed_label = (
                            "Barrido Escala HDBSCAN 3D (10..120 + Polvo)"
                            if self.full_constellation_sweep
                            else "HDBSCAN 3D / Cascos P85 / MST"
                        )

                    precompute_manager.start_precompute(
                        force_refresh=force_refresh,
                        include_constellations=True,
                        full_constellation_sweep=self.full_constellation_sweep,
                    )
                    while precompute_manager.is_active:
                        time.sleep(1.0)
                        if self._stop_requested:
                            precompute_manager.cancel_precompute()
                            with self._lock:
                                self.state = "IDLE"
                            return

                with self._lock:
                    self.state = "COMPLETED" if not self._stop_requested else "IDLE"
                    self.current_phase_id = "completed"
                    self.current_phase_index = 5
                    self.overall_progress_pct = 100.0
            except Exception as exc:
                with self._lock:
                    self.state = "ERROR"
                    self.last_error = str(exc)

        self._worker_thread = threading.Thread(
            target=_projections_worker,
            daemon=True,
            name="ProjectionsOnlyWorker",
        )
        self._worker_thread.start()
        return self.get_status()

    def start_constellations_sweep_only(self, force_refresh: bool = False) -> Dict[str, Any]:
        """Ejecuta de inmediato el barrido de escala HDBSCAN 3D (10..120 + Polvo) sobre el mapa UMAP 3D."""
        with self._lock:
            if self.state == "RUNNING":
                raise RuntimeError("Hay un pipeline en ejecución.")

            self.state = "RUNNING"
            self.current_phase_index = 4
            self.current_phase_id = "constellations"
            self.speed_label = "Barrido Escala HDBSCAN 3D (10..120 + Polvo)"
            self.include_enrichment = False
            self.include_projections_and_constellations = True
            self.full_constellation_sweep = True
            self.include_lyrics_rag = False
            self._lyrics_substep = "idle"
            self._lyrics_note = ""
            self.start_time = time.time()
            self._stop_requested = False
            self._pause_requested = False
            self._pause_seen = False

        def _constellations_sweep_worker():
            try:
                precompute_manager.start_precompute(
                    force_refresh=force_refresh,
                    include_constellations=True,
                    full_constellation_sweep=True,
                )
                while precompute_manager.is_active:
                    time.sleep(1.0)
                    if self._stop_requested:
                        precompute_manager.cancel_precompute()
                        with self._lock:
                            self.state = "IDLE"
                        return

                with self._lock:
                    self.state = "COMPLETED" if not self._stop_requested else "IDLE"
                    self.current_phase_id = "completed"
                    self.current_phase_index = 5
                    self.overall_progress_pct = 100.0
            except Exception as exc:
                with self._lock:
                    self.state = "ERROR"
                    self.last_error = str(exc)

        self._worker_thread = threading.Thread(
            target=_constellations_sweep_worker,
            daemon=True,
            name="ConstellationsSweepOnlyWorker",
        )
        self._worker_thread.start()
        return self.get_status()

    def pause_pipeline(self) -> Dict[str, Any]:
        """Pausa el pipeline unificado y congela el sub-orquestador actualmente en ejecución."""
        with self._lock:
            self._pause_requested = True
            self._pause_seen = True
            if self.state == "RUNNING":
                self.state = "PAUSED"
                if self.current_phase_id == "audio_analysis":
                    analysis_orchestrator.pause_job()
                elif self.current_phase_id == "enrichment":
                    enrichment_orchestrator.pause_enrichment()
                elif self.current_phase_id == "lastfm_sync":
                    lastfm_sync_orchestrator.pause_sync()
                elif self.current_phase_id == "lyrics_rag":
                    if lyrics_orchestrator.get_status().get("is_running"):
                        lyrics_orchestrator.pause()
                    if lyrics_llm_orchestrator.get_status().get("is_running"):
                        lyrics_llm_orchestrator.pause()
                    if album_lyrics_llm_orchestrator.get_status().get("is_running"):
                        album_lyrics_llm_orchestrator.pause()
        return self.get_status()

    def resume_pipeline(self) -> Dict[str, Any]:
        """Reanuda el pipeline pausado exactamente donde se quedó."""
        with self._lock:
            self._pause_requested = False
            if self.state == "PAUSED":
                self.state = "RUNNING"
                if self.current_phase_id == "audio_analysis":
                    analysis_orchestrator.resume_job()
                elif self.current_phase_id == "enrichment":
                    enrichment_orchestrator.resume_enrichment()
                elif self.current_phase_id == "lastfm_sync":
                    lastfm_sync_orchestrator.resume_sync()
                elif self.current_phase_id == "lyrics_rag":
                    if lyrics_orchestrator.get_status().get("is_paused"):
                        lyrics_orchestrator.resume()
                    if lyrics_llm_orchestrator.get_status().get("is_paused"):
                        lyrics_llm_orchestrator.resume()
                    if album_lyrics_llm_orchestrator.get_status().get("is_paused"):
                        album_lyrics_llm_orchestrator.resume()
        return self.get_status()

    def stop_pipeline(self) -> Dict[str, Any]:
        """Detiene de forma limpia todo el pipeline de extremo a extremo."""
        with self._lock:
            self._stop_requested = True
            self._pause_requested = False
            self.state = "STOPPING"
            if self.current_phase_id == "audio_analysis":
                analysis_orchestrator.stop_job()
            elif self.current_phase_id == "enrichment":
                enrichment_orchestrator.stop_enrichment()
            elif self.current_phase_id == "lastfm_sync":
                lastfm_sync_orchestrator.stop_sync()
            elif self.current_phase_id == "plex_sync":
                plex_sync_orchestrator.stop_sync()
            elif self.current_phase_id in ("projections", "constellations"):
                precompute_manager.cancel_precompute()
            elif self.current_phase_id == "lyrics_rag":
                if lyrics_orchestrator.get_status().get("is_running"):
                    lyrics_orchestrator.stop()
                if lyrics_llm_orchestrator.get_status().get("is_running"):
                    lyrics_llm_orchestrator.stop()
                if album_lyrics_llm_orchestrator.get_status().get("is_running"):
                    album_lyrics_llm_orchestrator.stop()
        return self.get_status()

    def _wait_lyrics_substep(self, sub_orchestrator: Any) -> bool:
        """Espera a que concluya un sub-orquestador de letras respetando parada limpia. Devuelve False si se detuvo."""
        while sub_orchestrator.get_status().get("is_running"):
            if self._stop_requested:
                sub_orchestrator.stop()
                return False
            time.sleep(1.0)
        return not self._stop_requested

    def _wait_if_paused(self) -> bool:
        """Bloquea entre sub-fases mientras el pipeline esté en pausa. Devuelve False si se detuvo."""
        while self._pause_requested and not self._stop_requested:
            time.sleep(0.5)
        return not self._stop_requested

    def _run_pipeline_master_thread(self) -> None:
        """Hilo maestro que ejecuta secuencialmente las fases con control de parada."""
        try:
            # =========================================================================
            # FASE 1 & 2: Escaneo y Análisis Acústico DSP & IA
            # =========================================================================
            with self._lock:
                self.current_phase_index = 1
                self.current_phase_id = "audio_analysis"
                self.speed_label = f"Preset {self.preset} (CPU+GPU)"
                self._phase_started_at["audio_analysis"] = time.time()

            self._pause_seen = False
            t_audio_start = time.time()
            t_scan_end: Optional[float] = None

            analysis_orchestrator.start_or_resume_job(
                folder_path=self.folder_path or "",
                preset=self.preset,
                policy=self.policy,
                max_tracks=self.max_tracks,
                auto_precompute=False,  # El master controlará la fase 4 y 5
            )

            # Esperar a que concluya el análisis acústico
            while True:
                if self._stop_requested:
                    analysis_orchestrator.stop_job()
                    with self._lock:
                        self.state = "IDLE"
                    return

                st = analysis_orchestrator.get_status()
                state = st.get("state")
                if t_scan_end is None and state != "SCANNING":
                    t_scan_end = time.time()
                    with self._lock:
                        self._phase_started_at["audio_analysis"] = t_scan_end
                if state in ("COMPLETED", "IDLE"):
                    break
                if state == "ERROR":
                    raise RuntimeError(st.get("last_error") or "Error en análisis acústico")
                time.sleep(1.0)

            try:
                pipeline_estimator.invalidate_cache()
                if not self._pause_seen:
                    t_audio_end = time.time()
                    scan_end = t_scan_end or t_audio_end
                    pipeline_estimator.record_rate_sample(
                        "scan",
                        int(st.get("total_discovered", 0) or 0),
                        scan_end - t_audio_start,
                    )
                    steady_items = int(st.get("last_steady_items", 0) or 0)
                    steady_secs = float(st.get("last_steady_seconds", 0.0) or 0.0)
                    startup_secs = float(st.get("last_startup_seconds", 0.0) or 0.0)
                    if startup_secs >= 1.0:
                        pipeline_estimator.record_fixed_sample(
                            f"audio_{self.preset}_startup",
                            startup_secs,
                        )
                    if steady_items > 0 and steady_secs > 0.0:
                        pipeline_estimator.record_rate_sample(
                            f"audio_{self.preset}",
                            steady_items,
                            steady_secs,
                        )
                    else:
                        pipeline_estimator.record_rate_sample(
                            f"audio_{self.preset}",
                            int(st.get("processed_in_job", 0) or 0),
                            t_audio_end - scan_end,
                        )
            except Exception:
                pass

            if self._stop_requested:
                with self._lock:
                    self.state = "IDLE"
                return

            # =========================================================================
            # FASE 3: Enriquecimiento Online de Metadatos y Géneros (Opcional)
            # =========================================================================
            if self.include_enrichment and not self._stop_requested:
                with self._lock:
                    self.current_phase_index = 2
                    self.current_phase_id = "enrichment"
                    self.speed_label = "~0.69 tracks/s (MusicBrainz + Last.fm)"

                self._pause_seen = False
                t_enr_start = time.time()

                enrichment_orchestrator.start_enrichment(
                    mode="UNENRICHED_ONLY",
                    max_tracks=self.max_tracks,
                    override_genre=False,
                    override_year=False,
                )

                while True:
                    if self._stop_requested:
                        enrichment_orchestrator.stop_enrichment()
                        with self._lock:
                            self.state = "IDLE"
                        return

                    est = enrichment_orchestrator.get_status()
                    estate = est.get("state")
                    if estate in ("COMPLETED", "IDLE", "STOPPED"):
                        break
                    if estate == "ERROR":
                        logger.warning("Fase de enriquecimiento terminó con advertencias: %s", est.get("last_error"))
                        break  # No bloqueamos el pipeline completo si fallan peticiones web
                    time.sleep(1.2)

                try:
                    if not self._pause_seen:
                        pipeline_estimator.record_rate_sample(
                            "enrichment",
                            int(est.get("processed_tracks", 0) or 0),
                            time.time() - t_enr_start,
                        )
                except Exception:
                    pass

            if self._stop_requested:
                with self._lock:
                    self.state = "IDLE"
                return

            # =========================================================================
            # FASE 3B: Sincronización Incremental & Re-vinculación Last.fm / Traza (Opcional)
            # =========================================================================
            if self.include_lastfm_sync and not self._stop_requested:
                if lastfm_scrobble_service.is_scrobble_source_configured():
                    with self._lock:
                        self.current_phase_index = 2
                        self.current_phase_id = "lastfm_sync"
                        self.speed_label = "Sincronizando scrobbles (Traza / Last.fm)"
                        self._phase_started_at["lastfm_sync"] = time.time()
                    try:
                        self._pause_seen = False
                        t_lfm_start = time.time()
                        lastfm_sync_orchestrator.run_sync_blocking(
                            mode="INCREMENTAL",
                            relink_existing=True,
                        )
                        try:
                            if not self._pause_seen:
                                pipeline_estimator.record_fixed_sample("lastfm_sync", time.time() - t_lfm_start)
                        except Exception:
                            pass
                    except Exception as lfm_exc:
                        logger.warning("Sincronización Last.fm en pipeline terminó con advertencia: %s", lfm_exc)
                else:
                    lfm_sum = get_lastfm_summary()
                    if lfm_sum.get("total_scrobbles", 0) > 0:
                        try:
                            recalculate_and_relink_lastfm_stats(relink_orphans=True)
                        except Exception as relink_exc:
                            logger.warning("No se pudieron re-vincular scrobbles previos: %s", relink_exc)

            if self._stop_requested:
                with self._lock:
                    self.state = "IDLE"
                return

            # =========================================================================
            # FASE 3C: Importación y Re-vinculación de Estrellas Plex (Opcional)
            # =========================================================================
            if self.include_plex_sync and not self._stop_requested:
                if plex_rating_service.is_configured():
                    with self._lock:
                        self.current_phase_index = 2
                        self.current_phase_id = "plex_sync"
                        self.speed_label = f"Sincronizando estrellas Plex ({plex_rating_service.get_source_mode().upper()})"
                        self._phase_started_at["plex_sync"] = time.time()
                    try:
                        self._pause_seen = False
                        t_plex_start = time.time()
                        plex_sync_orchestrator.run_sync_blocking()
                        try:
                            if not self._pause_seen:
                                pipeline_estimator.record_fixed_sample("plex_sync", time.time() - t_plex_start)
                        except Exception:
                            pass
                    except Exception as px_exc:
                        logger.warning("Sincronización Plex en pipeline terminó con advertencia: %s", px_exc)
                else:
                    px_sum = get_plex_summary()
                    if px_sum.get("total_plex_items", 0) > 0:
                        try:
                            recalculate_and_relink_plex_stats(relink_orphans=True)
                        except Exception as relink_px_exc:
                            logger.warning("No se pudieron re-vincular estrellas Plex previas: %s", relink_px_exc)

            if self._stop_requested:
                with self._lock:
                    self.state = "IDLE"
                return

            # =========================================================================
            # FASE 4: Mapa 3D (UMAP 3D Ultra-Híbrido k-NN GPU)
            # =========================================================================
            if self.include_projections_and_constellations and not self._stop_requested:
                sig = get_completed_library_signature()
                if sig[0] > 0:
                    with self._lock:
                        self.current_phase_index = 3
                        self.current_phase_id = "projections"
                        self.speed_label = "UMAP 3D Ultra-Híbrido (GPU k-NN)"

                    self._pause_seen = False
                    t_proj_start = time.time()

                    precompute_manager.start_precompute(
                        force_refresh=False,
                        include_constellations=False,
                    )

                    while precompute_manager.is_active:
                        if self._stop_requested:
                            precompute_manager.cancel_precompute()
                            with self._lock:
                                self.state = "IDLE"
                            return
                        time.sleep(1.0)

                    did_proj_compute = int(precompute_manager.get_status().get("last_computed_projections", 0) or 0) > 0

                    # =========================================================================
                    # FASE 5: Constelaciones Sonoras (HDBSCAN P85 & Cascos Convexos 3D)
                    # =========================================================================
                    if not self._stop_requested:
                        with self._lock:
                            self.current_phase_index = 4
                            self.current_phase_id = "constellations"
                            self.speed_label = (
                                "Barrido Escala HDBSCAN 3D (10..120 + Polvo)"
                                if self.full_constellation_sweep
                                else "HDBSCAN 3D / Cascos P85 / MST"
                            )

                        precompute_manager.start_precompute(
                            force_refresh=False,
                            include_constellations=True,
                            full_constellation_sweep=self.full_constellation_sweep,
                        )

                        while precompute_manager.is_active:
                            if self._stop_requested:
                                precompute_manager.cancel_precompute()
                                with self._lock:
                                    self.state = "IDLE"
                                return
                            time.sleep(1.0)

                        did_constel_compute = int(precompute_manager.get_status().get("last_computed_constellations", 0) or 0) > 0

                        try:
                            # Solo registrar muestra normalizada cuando realmente se calcularon UMAP + constelaciones
                            # (evita envenenar la velocidad con ejecuciones de reutilización de caché en disco)
                            if (
                                not self._pause_seen
                                and not self._stop_requested
                                and did_proj_compute
                                and did_constel_compute
                            ):
                                proj_key = "projections_sweep" if self.full_constellation_sweep else "projections_base"
                                pipeline_estimator.record_norm_sample(
                                    proj_key,
                                    time.time() - t_proj_start,
                                    int(sig[0] or 0),
                                )
                        except Exception:
                            pass

            # =========================================================================
            # FASE 6: Base de Datos Temática de Letras, LM Studio / Ollama & RAG (Opcional)
            # =========================================================================
            if self.include_lyrics_rag and not self._stop_requested:
                with self._lock:
                    self.current_phase_index = 5
                    self.current_phase_id = "lyrics_rag"
                    self._lyrics_substep = "capturing"
                    self._lyrics_note = ""
                    self.speed_label = "Captura de letras (.lrc / LRCLIB)"

                try:
                    # Subfase 6A: Captura local (.lrc / tags) + LRCLIB sin encadenar LLM aún
                    lyrics_orchestrator.start(
                        limit=500000,
                        use_lrclib=True,
                        include_not_found=False,
                        include_instrumental=False,
                        force=False,
                        chain_llm=False,
                    )
                    if not self._wait_lyrics_substep(lyrics_orchestrator):
                        with self._lock:
                            self.state = "IDLE"
                        return

                    try:
                        cap_st = lyrics_orchestrator.get_status()
                        pipeline_estimator.record_rate_sample(
                            "lyrics_capture",
                            int(cap_st.get("processed", 0) or 0),
                            float(cap_st.get("elapsed_seconds", 0.0) or 0.0),
                        )
                    except Exception:
                        pass

                    if not self._wait_if_paused():
                        with self._lock:
                            self.state = "IDLE"
                        return

                    # Subfase 6B + 6C: Análisis Temático LLM (Pistas + Clustering + Álbumes)
                    if self.include_lyrics_llm and not self._stop_requested:
                        l_settings = get_lyrics_settings()
                        reachable, models, _ = probe_local_llm_server(
                            l_settings.get("ollama_base_url"),
                            use_cache=False,
                        )
                        if not reachable or not models:
                            logger.warning(
                                "Fase 6B omitida: LM Studio / Ollama no responde o no tiene modelos cargados."
                            )
                            with self._lock:
                                self._lyrics_substep = "llm_unavailable"
                                self._lyrics_note = "LM Studio / Ollama sin modelo activo · solo captura completada"
                        else:
                            backend_choice = l_settings.get("llm_backend", "ollama")
                            model_choice = l_settings.get("ollama_model") or None
                            summary = get_lyrics_library_summary()

                            if summary.get("llm_pending", 0) > 0 and not self._stop_requested:
                                with self._lock:
                                    self._lyrics_substep = "llm_tracks"
                                    self.speed_label = f"Análisis Temático IA ({models[0]})"
                                lyrics_llm_orchestrator.start(
                                    limit=500000,
                                    backend=backend_choice,
                                    model_name=model_choice,
                                    force=False,
                                    auto_cluster_topics=True,
                                    include_albums=False,
                                )
                                if not self._wait_lyrics_substep(lyrics_llm_orchestrator):
                                    with self._lock:
                                        self.state = "IDLE"
                                    return

                            if not self._wait_if_paused():
                                with self._lock:
                                    self.state = "IDLE"
                                return

                            summary = get_lyrics_library_summary()
                            if (
                                summary.get("albums_eligible", 0) > summary.get("albums_analyzed", 0)
                                and not self._stop_requested
                            ):
                                with self._lock:
                                    self._lyrics_substep = "llm_albums"
                                    self.speed_label = "Análisis Conceptual de Álbumes IA"
                                album_lyrics_llm_orchestrator.start(
                                    limit=50000,
                                    backend=backend_choice,
                                    model_name=model_choice,
                                    force=False,
                                )
                                if not self._wait_lyrics_substep(album_lyrics_llm_orchestrator):
                                    with self._lock:
                                        self.state = "IDLE"
                                    return

                            with self._lock:
                                self._lyrics_substep = "done"
                    else:
                        with self._lock:
                            self._lyrics_substep = "done"
                except Exception as lyr_exc:
                    logger.warning("Fase 6 (Letras & RAG) terminó con advertencia: %s", lyr_exc)
                    with self._lock:
                        self._lyrics_note = f"Advertencia en Letras & RAG: {lyr_exc}"

            if self._stop_requested:
                with self._lock:
                    self.state = "IDLE"
                return

            # =========================================================================
            # FINALIZACIÓN: 100% Completo y Listo
            # =========================================================================
            with self._lock:
                self.state = "COMPLETED" if not self._stop_requested else "IDLE"
                self.current_phase_id = "completed"
                self.current_phase_index = 6
                self.overall_progress_pct = 100.0
                self.elapsed_seconds = time.time() - (self.start_time or time.time())
                self.eta_seconds = 0.0

            try:
                from database import get_db_connection
                with get_db_connection() as conn:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception:
                pass

        except Exception as exc:
            logger.exception("Error en ejecución del pipeline maestro: %s", exc)
            with self._lock:
                self.state = "ERROR"
                self.last_error = str(exc)


# Instancia singleton del orquestador maestro
pipeline_orchestrator = PipelineMasterOrchestrator()
