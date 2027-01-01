"""Servidor principal FastAPI para la aplicación de Visualización Musical 2D/3D y Análisis DSP."""

import asyncio
from contextlib import asynccontextmanager
import logging
import os
import socket
import sqlite3
from typing import Any, Dict, List, Literal, Optional, Tuple
from urllib.parse import urlparse
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

from config import (
    PRESET_CONFIGS,
    PUBLIC_URL,
    SUPPORTED_EXTENSIONS,
    get_extra_llm_endpoints,
)
from database import (
    append_chat_message,
    clear_database,
    clear_lyrics_database,
    create_chat_session,
    delete_chat_session,
    fetch_lyric_albums,
    fetch_lyric_topics,
    fetch_lyrics_macro_themes_stats,
    fetch_track_by_id,
    fetch_track_lyrics_detail,
    fetch_track_recent_scrobbles,
    get_app_setting,
    get_chat_session_detail,
    get_last_analyzed_folder,
    get_lastfm_summary,
    get_library_summary_counts,
    get_lyric_album_by_id,
    get_lyrics_library_summary,
    get_plex_summary,
    get_recent_folders,
    get_traza_sync_summary,
    init_db,
    invalidate_lyrics_summary_cache,
    list_chat_sessions,
    prune_old_chat_sessions,
    save_audio_llm_tags,
    search_lyrics_database_tracks,
    search_tracks_simple,
    set_app_setting,
    sync_file_added_dates_from_disk,
    update_chat_session,
)
from models import (
    AlbumLyricsLLMStartRequest,
    AlbumLyricsLLMStatusResponse,
    AlbumReprocessTracksResponse,
    AnalysisProgressResponse,
    ArtworkCacheSummary,
    ArtworkPrecacheStartRequest,
    ArtworkPrecacheStatusResponse,
    AudioLabLoadRequest,
    AudioLabQueryRequest,
    AudioLabQueryResponse,
    AudioLabSaveTagsRequest,
    AudioLabStatusResponse,
    AudioWaveformResponse,
    ChatSessionCreateRequest,
    ChatSessionDetailResponse,
    ChatSessionListResponse,
    ChatSessionPruneRequest,
    ChatSessionPruneResponse,
    ChatSessionSummary,
    ChatSessionUpdateRequest,
    ConstellationRequest,
    ConstellationResponse,
    ConstellationSweepRequest,
    ConstellationSweepStatusResponse,
    EnrichmentProgressResponse,
    EnrichmentStartRequest,
    ExternalPreviewResolveRequest,
    ExternalPreviewResolveResponse,
    FeatureSpaceType,
    LastFmConfigUpdateRequest,
    LastFmSyncStartRequest,
    LastFmSyncStatusResponse,
    LyricAlbumProfileItem,
    LyricAlbumsListResponse,
    LyricsCaptureStartRequest,
    LyricsCaptureStatusResponse,
    LyricsChatFollowupRequest,
    LyricsChatFollowupResponse,
    LyricsChatRequest,
    LyricsChatResponse,
    LyricsDatabaseOverviewResponse,
    LyricsDatabaseSearchResponse,
    LyricsInitialSuggestionsResponse,
    LyricsLibrarySummary,
    LyricsLLMStartRequest,
    LyricsLLMStatusResponse,
    LyricsSettingsResponse,
    LyricsSettingsUpdateRequest,
    GeniusLookupResponse,
    ManualLyricsUpdateRequest,
    PipelineEstimateResponse,
    PipelineStartRequest,
    PipelineStatusResponse,
    PlexConfigUpdateRequest,
    PlexSyncStartRequest,
    PlexSyncStatusResponse,
    PlexTestRequest,
    PrecomputeStatusResponse,
    PresetType,
    ProjectionRequest,
    ProjectionResponse,
    ReanalysisPolicy,
    RecommendationEntityDetailResponse,
    RecommendationFeedbackRequest,
    RecommendationGraphSyncStartRequest,
    RecommendationGraphSyncStatusResponse,
    RecommendationListResponse,
    RecommendationM3uExportRequest,
    RecommendationWishlistResponse,
    DiscoverAdvisorBriefingRequest,
    DiscoverAdvisorBriefingResponse,
    DiscoverAdvisorExplainRequest,
    DiscoverAdvisorExplainResponse,
    DuplicateScanRequest,
    DuplicateScanResponse,
    GenreTaxonomyStartRequest,
    GenreTaxonomyStatusResponse,
    GenreTaxonomySummaryResponse,
    NewReleasesListResponse,
    NewReleasesSyncStartRequest,
    NewReleasesSyncStatusResponse,
    ScalingType,
    SetAutoPrecomputeRequest,
    StartAnalysisRequest,
    StartPrecomputeRequest,
    SystemMetricsResponse,
    TrackDetailResponse,
    TrackLyricsDetailResponse,
    TrackRatingUpdateRequest,
    TrackRatingUpdateResponse,
    TrackSearchResultItem,
    TrackSimilarityResponse,
    ExperimentDissimilarTrackResponse,
    ExperimentTrackPickerItem,
    TrackTransitionRequest,
    TrackTransitionResponse,
    TrazaConfigUpdateRequest,
    TrazaTestRequest,
)
from services.analysis_manager import analysis_orchestrator
from services.artwork_service import (
    artwork_precache_orchestrator,
    get_track_artwork_response,
    reset_artwork_cache_on_db_clear,
)
from services.audio_llm_service import get_vram_telemetry
from services.audio_streamer import clear_waveform_mem_cache, compute_track_waveform, stream_track_audio
from services.pipeline_estimator import build_pipeline_estimate
from services.lyrics_llm_service import (
    _pick_server_model,
    album_lyrics_llm_orchestrator,
    generate_initial_chat_suggestions,
    generate_lyrics_followup_questions,
    get_lyrics_settings,
    invalidate_rag_cache_for_db,
    lyrics_llm_orchestrator,
    probe_local_llm_server,
    probe_ollama_server,
    query_lyrics_chatbot,
    rebuild_topic_clusters,
    stream_query_lyrics_chatbot,
    update_lyrics_settings,
    update_rag_cache_track_rating,
)

_DEFAULT_PROBE_OLLAMA_SERVER = probe_ollama_server
from services.lyrics_service import (
    lookup_genius_song_metadata,
    lyrics_orchestrator,
    save_manual_track_lyrics,
)
from services.constellation_engine import (
    clear_constellation_caches,
    compute_constellations,
    constellation_sweep_manager,
    get_constellation_sweep_stats,
)
from services.external_enrichment import (
    enrichment_orchestrator,
    external_enrichment_service,
)
from services.lastfm_scrobble_service import (
    lastfm_scrobble_service,
    lastfm_sync_orchestrator,
)
from services.plex_rating_service import (
    plex_rating_service,
    plex_sync_orchestrator,
)
from services.traza_sync_service import traza_sync_service
from services.pipeline_orchestrator import pipeline_orchestrator
from services.precompute_engine import precompute_manager
from services.projection_engine import (
    compute_acoustic_similarity,
    compute_library_projection,
    get_demo_track_detail,
    warmup_projection_engines,
)
from services.audio_llm_service import audio_llm_service
from services.ipc_manager import read_telemetry
from services.system_metrics import get_system_metrics
from services.preview_resolver_service import preview_resolver_service
from services.new_releases_service import (
    compute_new_releases,
    new_releases_sync_orchestrator,
)
from services.genre_taxonomy_service import genre_taxonomy_orchestrator
from services.discover_advisor_service import (
    explain_recommendation_item,
    generate_rediscovery_briefing,
)
from services.experiments_service import (
    compute_track_transition,
    find_most_dissimilar_track,
    invalidate_experiments_cache,
    search_experiment_tracks,
)
from database import clear_genre_taxonomy, get_genre_taxonomy_summary
from services.recommendation_service import (
    build_recommendations_m3u8,
    compute_recommendations,
    get_recommendation_entity_detail,
    invalidate_recommendations_caches,
    lastfm_graph_sync_orchestrator,
    list_wishlist_items,
    reconcile_wishlist_with_library,
    set_recommendation_feedback,
)
from services.worker_supervisor import worker_supervisor

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    init_db()
    worker_supervisor.start_worker()
    from services.neural_rag_engine import schedule_neural_rag_prewarm

    schedule_neural_rag_prewarm()
    try:
        yield
    finally:
        for orch, stop_name in (
            (artwork_precache_orchestrator, "stop"),
            (lastfm_sync_orchestrator, "stop_sync"),
            (plex_sync_orchestrator, "stop_sync"),
            (lastfm_graph_sync_orchestrator, "stop_sync"),
            (new_releases_sync_orchestrator, "stop_sync"),
            (genre_taxonomy_orchestrator, "stop"),
            (lyrics_orchestrator, "stop"),
            (lyrics_llm_orchestrator, "stop"),
            (album_lyrics_llm_orchestrator, "stop"),
        ):
            try:
                fn = getattr(orch, stop_name, None)
                if callable(fn):
                    fn()
            except Exception:
                pass
        for svc, close_name in (
            (preview_resolver_service, "close"),
            (traza_sync_service, "close_client"),
            (plex_rating_service, "close_client"),
            (external_enrichment_service, "close_client"),
            (lastfm_scrobble_service, "close_client"),
        ):
            try:
                fn = getattr(svc, close_name, None)
                if callable(fn):
                    await fn()
            except Exception:
                pass
        worker_supervisor.shutdown()


app = FastAPI(
    lifespan=_lifespan,
    title="Sonic Anima API",
    description=(
        "Backend local de alta precisión para musicología IA, análisis acústico/lírico, "
        "descubrimiento híbrido y exploración de bibliotecas musicales (~30.000 pistas FLAC/WAV/MP3)."
    ),
    version="1.0.0",
)


@app.exception_handler(sqlite3.OperationalError)
async def sqlite_operational_error_handler(request: Request, exc: sqlite3.OperationalError) -> JSONResponse:
    msg = str(exc or "")
    lower = msg.lower()
    if "locked" in lower or "busy" in lower:
        logging.getLogger("sonic_anima.api").warning(
            "SQLite busy/locked en %s %s: %s", request.method, request.url.path, msg
        )
        return JSONResponse(
            status_code=503,
            content={
                "detail": "La base de datos está ocupada temporalmente por otra operación. Vuelve a intentarlo en unos segundos."
            },
        )
    logging.getLogger("sonic_anima.api").exception(
        "SQLite OperationalError en %s %s", request.method, request.url.path
    )
    return JSONResponse(
        status_code=500,
        content={"detail": f"Error interno de base de datos: {msg}"},
    )

_DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]
if PUBLIC_URL and PUBLIC_URL not in _DEFAULT_CORS_ORIGINS:
    _DEFAULT_CORS_ORIGINS.append(PUBLIC_URL)
_env_cors = os.environ.get("SONIC_ANIMA_CORS_ORIGINS", "").strip()
_ALLOWED_CORS_ORIGINS = (
    [o.strip() for o in _env_cors.split(",") if o.strip()] if _env_cors else _DEFAULT_CORS_ORIGINS
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_CORS_ORIGINS,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[0-1])\.\d+\.\d+)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
)


def _require_destructive_confirmation(request: Request) -> None:
    """Exige confirmación explícita en endpoints destructivos para mitigar CSRF accidental o malicioso."""
    hdr = (request.headers.get("X-Confirm-Destructive") or "").strip().lower()
    qp = (request.query_params.get("confirm") or "").strip().lower()
    if hdr in ("true", "1", "yes") or qp in ("true", "1", "yes"):
        return
    raise HTTPException(
        status_code=400,
        detail="Confirmación explícita requerida (X-Confirm-Destructive: true).",
    )


def _validate_http_url(raw_url: Optional[str], label: str) -> None:
    if not raw_url or not str(raw_url).strip():
        return
    parsed = urlparse(str(raw_url).strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise HTTPException(
            status_code=400,
            detail=f"URL de {label} inválida: debe usar http:// o https:// y un host válido.",
        )
class _SelectiveGZipMiddleware(GZipMiddleware):
    """Evita comprimir flujos SSE (/stream) y previews WebP (/artwork) ya comprimidas."""

    async def __call__(self, scope, receive, send) -> None:  # type: ignore[override]
        if scope.get("type") == "http":
            req_path = str(scope.get("path") or "")
            if req_path.endswith("/stream") or req_path.endswith("/artwork"):
                await self.app(scope, receive, send)
                return
        await super().__call__(scope, receive, send)


app.add_middleware(_SelectiveGZipMiddleware, minimum_size=1024, compresslevel=1)


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    worker_alive = worker_supervisor.is_worker_alive()
    hb = read_telemetry("worker_heartbeat", max_age_sec=5.0)
    return {
        "status": "ok",
        "supported_formats": sorted(list(SUPPORTED_EXTENSIONS)),
        "presets": PRESET_CONFIGS,
        "library_counts": get_library_summary_counts(),
        "worker": {
            "alive": worker_alive,
            "pid": worker_supervisor.worker_pid,
            "heartbeat": hb is not None,
        },
        "extra_llm_endpoints": get_extra_llm_endpoints(),
    }


@app.get("/api/system/metrics", response_model=SystemMetricsResponse)
def read_system_metrics() -> Dict[str, Any]:
    """Devuelve carga de CPU, RAM libre, VRAM libre y uso de GPU del servidor."""
    return get_system_metrics()


@app.post("/api/worker/restart")
def restart_worker_process() -> Dict[str, Any]:
    """Fuerza un hard-kill y reinicio instantáneo del proceso worker."""
    success = worker_supervisor.force_kill_and_respawn()
    return {
        "status": "ok" if success else "error",
        "worker_pid": worker_supervisor.worker_pid,
        "alive": worker_supervisor.is_worker_alive(),
    }


# ---------------------------------------------------------------------------
# PESTAÑA 1: Proyecciones 2D/3D (t-SNE, UMAP, PCA, Ejes Manuales) e Inspección
# ---------------------------------------------------------------------------
@app.post("/api/projection", response_model=ProjectionResponse)
def generate_projection(req: ProjectionRequest) -> Dict[str, Any]:
    return compute_library_projection(
        algorithm=req.algorithm,
        dimensions=req.dimensions,
        scaling=req.scaling,
        feature_space=req.feature_space,
        axis_x=req.axis_x,
        axis_y=req.axis_y,
        axis_z=req.axis_z,
        perplexity=req.perplexity,
        n_neighbors=req.n_neighbors,
        min_dist=req.min_dist,
        use_demo_if_empty=req.use_demo_if_empty,
        demo_count=req.demo_count,
        coords_only=req.coords_only,
        cached_count=req.cached_count,
        cached_is_demo=req.cached_is_demo,
        force_refresh=req.force_refresh,
        allow_compute=req.allow_compute,
    )


@app.get("/api/projection/cache/status", response_model=PrecomputeStatusResponse)
def get_projection_cache_status() -> Dict[str, Any]:
    """Consulta el estado del pre-cálculo masivo mediante snapshot IPC ultrarrápido (<0.2ms)."""
    max_age = None if worker_supervisor.is_worker_alive() else 15.0
    telemetry = read_telemetry("precompute", max_age_sec=max_age)
    if telemetry:
        return telemetry
    return precompute_manager.get_status()


@app.post("/api/projection/cache/precompute", response_model=PrecomputeStatusResponse)
def start_projection_precompute(req: StartPrecomputeRequest) -> Dict[str, Any]:
    """Inicia el preprocesamiento masivo en segundo plano de las proyecciones seleccionadas en el Worker."""
    try:
        res = worker_supervisor.dispatch_command_and_wait(
            "precompute.start",
            {
                "algorithms": req.algorithms,
                "scalings": req.scalings,
                "feature_spaces": req.feature_spaces,
                "force_refresh": req.force_refresh,
                "include_constellations": req.include_constellations,
                "full_constellation_sweep": req.full_constellation_sweep,
            },
        )
        if res:
            return res
        return read_telemetry("precompute") or precompute_manager.get_status()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/projection/cache/cancel", response_model=PrecomputeStatusResponse)
def cancel_projection_precompute() -> Dict[str, Any]:
    """Cancela limpiamente la tarea de preprocesamiento en curso."""
    res = worker_supervisor.dispatch_command_and_wait("precompute.cancel", {})
    if res:
        return res
    return read_telemetry("precompute") or precompute_manager.get_status()


@app.post("/api/constellations", response_model=ConstellationResponse)
def generate_constellations(req: ConstellationRequest) -> Dict[str, Any]:
    """Detecta constelaciones sonoras no supervisadas (HDBSCAN / K-Means), cascos convexos P85, líneas MST y nombres híbridos."""
    return compute_constellations(
        algorithm=req.algorithm,
        dimensions=req.dimensions,
        scaling=req.scaling,
        feature_space=req.feature_space,
        axis_x=req.axis_x,
        axis_y=req.axis_y,
        axis_z=req.axis_z,
        perplexity=req.perplexity,
        n_neighbors=req.n_neighbors,
        min_dist=req.min_dist,
        use_demo_if_empty=req.use_demo_if_empty,
        demo_count=req.demo_count,
        clustering_space=req.clustering_space,
        clustering_method=req.clustering_method,
        min_cluster_size=req.min_cluster_size,
        n_clusters=req.n_clusters,
        assign_noise=req.assign_noise,
        core_percentile=req.core_percentile,
        force_refresh=req.force_refresh,
        allow_compute=req.allow_compute,
    )


@app.post("/api/constellations/sweep/start", response_model=ConstellationSweepStatusResponse)
def start_constellation_sweep(req: ConstellationSweepRequest) -> Dict[str, Any]:
    """Inicia el barrido en segundo plano para precomputar toda la escala de constelaciones en el Worker."""
    res = worker_supervisor.dispatch_command_and_wait(
        "constellations.sweep_start",
        {
            "algorithm": req.algorithm,
            "dimensions": req.dimensions,
            "scaling": req.scaling,
            "feature_space": req.feature_space,
            "axis_x": req.axis_x,
            "axis_y": req.axis_y,
            "axis_z": req.axis_z,
            "spaces": req.spaces,
            "methods": req.methods,
            "force_refresh": req.force_refresh,
        },
    )
    if res:
        return res
    return read_telemetry("constellations_sweep") or constellation_sweep_manager.get_status()


@app.get("/api/constellations/sweep/status", response_model=ConstellationSweepStatusResponse)
def get_constellation_sweep_status(
    algorithm: str = "umap",
    dimensions: int = 3,
    scaling: str = "robust",
    feature_space: str = "ultra_hybrid",
) -> Dict[str, Any]:
    """Obtiene el estado de ejecución y cobertura de caché del barrido mediante snapshot IPC (<0.2ms)."""
    max_age = None if worker_supervisor.is_worker_alive() else 15.0
    telemetry = read_telemetry("constellations_sweep", max_age_sec=max_age)
    if telemetry:
        return telemetry
    return constellation_sweep_manager.get_status(
        algorithm=algorithm,
        dimensions=dimensions,
        scaling=scaling,
        feature_space=feature_space,
    )


@app.post("/api/constellations/sweep/cancel", response_model=ConstellationSweepStatusResponse)
def cancel_constellation_sweep() -> Dict[str, Any]:
    """Cancela el barrido masivo de constelaciones en curso."""
    res = worker_supervisor.dispatch_command_and_wait("constellations.sweep_cancel", {})
    if res:
        return res
    return read_telemetry("constellations_sweep") or constellation_sweep_manager.cancel_sweep()



@app.get("/api/tracks/{track_id}", response_model=TrackDetailResponse)
def get_track_details(track_id: int, is_demo: bool = Query(default=False)) -> Dict[str, Any]:
    if is_demo:
        return get_demo_track_detail(track_id)
    row = fetch_track_by_id(track_id)
    if not row:
        return get_demo_track_detail(track_id)
    row["lyrics_data"] = fetch_track_lyrics_detail(track_id)
    row["recent_scrobbles"] = fetch_track_recent_scrobbles(track_id, limit=12)
    return row


@app.get("/api/tracks/{track_id}/similarity", response_model=TrackSimilarityResponse)
def get_track_similarity(
    track_id: int,
    feature_space: FeatureSpaceType = Query(default="ultra_hybrid"),
    scaling: ScalingType = Query(default="robust"),
    is_demo: bool = Query(default=False),
    demo_count: int = Query(default=30000),
) -> Dict[str, Any]:
    return compute_acoustic_similarity(
        track_id=track_id,
        feature_space=feature_space,
        scaling=scaling,
        is_demo=is_demo,
        demo_count=demo_count,
    )


@app.get("/api/audio/{track_id}/waveform", response_model=AudioWaveformResponse)
def get_track_audio_waveform(
    track_id: int,
    points: int = Query(default=96, ge=32, le=240),
    is_demo: bool = Query(default=False),
) -> Dict[str, Any]:
    """Devuelve la envolvente de picos normalizados y verifica si el archivo físico está disponible."""
    return compute_track_waveform(track_id=track_id, points=points, is_demo=is_demo)


@app.get("/api/audio/{track_id}/stream")
@app.head("/api/audio/{track_id}/stream")
def stream_track_audio_endpoint(
    track_id: int,
    is_demo: bool = Query(default=False),
) -> Response:
    """Streaming de audio local con soporte RFC 7233 (HTTP 206 Partial Content / Range requests)."""
    return stream_track_audio(track_id=track_id, is_demo=is_demo)


@app.get("/api/audio/{track_id}/artwork")
@app.head("/api/audio/{track_id}/artwork")
def get_track_artwork_endpoint(
    request: Request,
    track_id: int,
    size: Literal["sm", "md"] = Query(default="sm"),
    is_demo: bool = Query(default=False),
) -> Response:
    """Sirve la preview WebP (sm/md) extraída de la metadata individual de la pista."""
    return get_track_artwork_response(
        track_id=track_id,
        size=size,
        is_demo=is_demo,
        if_none_match=request.headers.get("if-none-match"),
    )


@app.get("/api/artwork/precache/status", response_model=ArtworkPrecacheStatusResponse)
def get_artwork_precache_status() -> Dict[str, Any]:
    """Devuelve la cobertura de previews WebP y el estado del pre-procesado por lotes."""
    return artwork_precache_orchestrator.get_status()


@app.post("/api/artwork/precache/start", response_model=ArtworkPrecacheStatusResponse)
def start_artwork_precache(req: Optional[ArtworkPrecacheStartRequest] = None) -> Dict[str, Any]:
    """Inicia en segundo plano la generación masiva de previews WebP en caché local."""
    payload = req or ArtworkPrecacheStartRequest()
    try:
        return artwork_precache_orchestrator.start(
            force_refresh=payload.force_refresh,
            workers=payload.workers,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/artwork/precache/pause", response_model=ArtworkPrecacheStatusResponse)
def pause_artwork_precache() -> Dict[str, Any]:
    """Pausa el pre-procesado de previews de carátulas."""
    return artwork_precache_orchestrator.pause()


@app.post("/api/artwork/precache/resume", response_model=ArtworkPrecacheStatusResponse)
def resume_artwork_precache() -> Dict[str, Any]:
    """Reanuda el pre-procesado de previews de carátulas."""
    return artwork_precache_orchestrator.resume()


@app.post("/api/artwork/precache/stop", response_model=ArtworkPrecacheStatusResponse)
def stop_artwork_precache() -> Dict[str, Any]:
    """Detiene el pre-procesado de previews de carátulas."""
    return artwork_precache_orchestrator.stop()


@app.post("/api/artwork/cache/clear", response_model=ArtworkPrecacheStatusResponse)
def clear_artwork_cache() -> Dict[str, Any]:
    """Limpia la caché local de previews WebP de carátulas."""
    try:
        return artwork_precache_orchestrator.clear_cache()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# PIPELINE MAESTRO UNIFICADO (CENTRO DE PROCESAMIENTO Y FLOWCHART)
# ---------------------------------------------------------------------------
@app.get("/api/pipeline/status", response_model=PipelineStatusResponse)
def get_pipeline_status() -> Dict[str, Any]:
    """Obtiene el estado completo y unificado de todas las fases del pipeline mediante snapshot IPC (<0.2ms)."""
    max_age = None if worker_supervisor.is_worker_alive() else 15.0
    telemetry = read_telemetry("pipeline", max_age_sec=max_age)
    if telemetry:
        return telemetry
    return pipeline_orchestrator.get_status()


@app.get("/api/pipeline/estimate", response_model=PipelineEstimateResponse)
def get_pipeline_estimate(
    folder_path: str = Query(default=""),
    preset: PresetType = Query(default="DEEP"),
    policy: ReanalysisPolicy = Query(default="UPGRADE_QUALITY"),
    include_enrichment: bool = Query(default=True),
    include_lastfm_sync: bool = Query(default=True),
    include_plex_sync: bool = Query(default=True),
    include_projections: bool = Query(default=True),
    full_constellation_sweep: bool = Query(default=False),
    include_lyrics_rag: bool = Query(default=False),
    include_lyrics_llm: bool = Query(default=True),
) -> Dict[str, Any]:
    """Calcula la estimación predictiva de tiempos del pipeline con recuentos y velocidades reales."""
    return build_pipeline_estimate(
        folder_path=folder_path,
        preset=preset,
        policy=policy,
        include_enrichment=include_enrichment,
        include_lastfm_sync=include_lastfm_sync,
        include_plex_sync=include_plex_sync,
        include_projections=include_projections,
        full_constellation_sweep=full_constellation_sweep,
        include_lyrics_rag=include_lyrics_rag,
        include_lyrics_llm=include_lyrics_llm,
    )


@app.post("/api/pipeline/start", response_model=PipelineStatusResponse)
def start_pipeline(req: PipelineStartRequest) -> Dict[str, Any]:
    """Inicia el pipeline maestro de extremo a extremo en el Worker."""
    try:
        res = worker_supervisor.dispatch_command_and_wait(
            "pipeline.start",
            {
                "folder_path": req.folder_path,
                "preset": req.preset,
                "include_enrichment": req.include_enrichment,
                "include_lastfm_sync": req.include_lastfm_sync,
                "include_plex_sync": req.include_plex_sync,
                "include_projections_and_constellations": req.include_projections_and_constellations,
                "full_constellation_sweep": req.full_constellation_sweep,
                "include_lyrics_rag": req.include_lyrics_rag,
                "include_lyrics_llm": req.include_lyrics_llm,
                "policy": req.policy,
                "max_tracks": req.max_tracks,
            },
        )
        if res:
            return res
        return read_telemetry("pipeline") or pipeline_orchestrator.get_status()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/start-projections", response_model=PipelineStatusResponse)
def start_projections_only(
    force_refresh: bool = Query(default=False),
    full_constellation_sweep: bool = Query(default=False),
) -> Dict[str, Any]:
    """Calcula de inmediato la Galaxia 3D y Constelaciones sin reanalizar audio."""
    try:
        res = worker_supervisor.dispatch_command_and_wait(
            "pipeline.start_projections_only",
            {
                "force_refresh": force_refresh,
                "full_constellation_sweep": full_constellation_sweep,
            },
        )
        if res:
            return res
        return read_telemetry("pipeline") or pipeline_orchestrator.get_status()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/start-constellations-sweep", response_model=PipelineStatusResponse)
def start_constellations_sweep_only(
    force_refresh: bool = Query(default=False),
) -> Dict[str, Any]:
    """Ejecuta de inmediato el barrido completo de constelaciones sobre las proyecciones existentes."""
    try:
        res = worker_supervisor.dispatch_command_and_wait(
            "pipeline.start_constellations_sweep_only",
            {"force_refresh": force_refresh},
        )
        if res:
            return res
        return read_telemetry("pipeline") or pipeline_orchestrator.get_status()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/pause", response_model=PipelineStatusResponse)
def pause_pipeline() -> Dict[str, Any]:
    """Pausa limpiamente el pipeline activo."""
    res = worker_supervisor.dispatch_command_and_wait("pipeline.pause", {})
    if res:
        return res
    return read_telemetry("pipeline") or pipeline_orchestrator.pause_pipeline()


@app.post("/api/pipeline/resume", response_model=PipelineStatusResponse)
def resume_pipeline() -> Dict[str, Any]:
    """Reanuda el pipeline pausado."""
    res = worker_supervisor.dispatch_command_and_wait("pipeline.resume", {})
    if res:
        return res
    return read_telemetry("pipeline") or pipeline_orchestrator.resume_pipeline()


@app.post("/api/pipeline/stop", response_model=PipelineStatusResponse)
def stop_pipeline() -> Dict[str, Any]:
    """Detiene el pipeline completo."""
    res = worker_supervisor.dispatch_command_and_wait("pipeline.stop", {}, timeout_sec=1.5)
    if res:
        return res
    # Si el worker está ocupado en un bucle nativo C/Numba (UMAP/HDBSCAN) y no contesta en 1.5s,
    # forzar reinicio limpio del proceso worker para parada instantánea:
    worker_supervisor.force_kill_and_respawn()
    return read_telemetry("pipeline") or pipeline_orchestrator.get_status()


# ---------------------------------------------------------------------------
# PESTAÑA 2: Motor de Análisis Acústico (3 Presets + Pausa/Reanudación)
# ---------------------------------------------------------------------------
@app.get("/api/analysis/presets")
def get_analysis_presets() -> Dict[str, Any]:
    return {
        "presets": PRESET_CONFIGS,
        "supported_extensions": sorted(list(SUPPORTED_EXTENSIONS)),
    }


@app.get("/api/analysis/status", response_model=AnalysisProgressResponse)
def get_analysis_status() -> Dict[str, Any]:
    max_age = None if worker_supervisor.is_worker_alive() else 15.0
    telemetry = read_telemetry("analysis", max_age_sec=max_age)
    if telemetry:
        return telemetry
    return analysis_orchestrator.get_status()


@app.post("/api/analysis/start", response_model=AnalysisProgressResponse)
def start_analysis(req: StartAnalysisRequest) -> Dict[str, Any]:
    try:
        res = worker_supervisor.dispatch_command_and_wait(
            "analysis.start",
            {
                "folder_path": req.folder_path,
                "preset": req.preset,
                "policy": req.policy,
                "max_workers": req.max_workers,
                "max_tracks": req.max_tracks,
                "auto_precompute": req.auto_precompute,
            },
        )
        if res:
            return res
        return read_telemetry("analysis") or analysis_orchestrator.get_status()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/analysis/auto-precompute")
def set_auto_precompute(req: SetAutoPrecomputeRequest) -> Dict[str, Any]:
    """Configura si se deben calcular automáticamente todas las proyecciones al finalizar el análisis."""
    res = worker_supervisor.dispatch_command_and_wait(
        "analysis.set_auto_precompute",
        {"auto_precompute": req.auto_precompute},
    )
    if res:
        return res
    analysis_orchestrator.set_auto_precompute(req.auto_precompute)
    return {"status": "ok", "auto_precompute": analysis_orchestrator.auto_precompute}


@app.post("/api/analysis/pause", response_model=AnalysisProgressResponse)
def pause_analysis() -> Dict[str, Any]:
    res = worker_supervisor.dispatch_command_and_wait("analysis.pause", {})
    if res:
        return res
    return read_telemetry("analysis") or analysis_orchestrator.pause_job()


@app.post("/api/analysis/resume", response_model=AnalysisProgressResponse)
def resume_analysis() -> Dict[str, Any]:
    res = worker_supervisor.dispatch_command_and_wait("analysis.resume", {})
    if res:
        return res
    return read_telemetry("analysis") or analysis_orchestrator.resume_job()


@app.post("/api/analysis/stop", response_model=AnalysisProgressResponse)
def stop_analysis() -> Dict[str, Any]:
    res = worker_supervisor.dispatch_command_and_wait("analysis.stop", {}, timeout_sec=1.5)
    if res:
        return res
    worker_supervisor.force_kill_and_respawn()
    return read_telemetry("analysis") or analysis_orchestrator.get_status()


@app.post("/api/library/sync-file-dates")
def sync_library_file_dates() -> Dict[str, Any]:
    """Sincroniza `tracks.file_added_at` desde `st_mtime` de disco mediante `os.scandir` rápido."""
    return sync_file_added_dates_from_disk()


# ---------------------------------------------------------------------------
# ENRIQUECIMIENTO ONLINE DE METADATOS Y GÉNEROS (TASK-002: MusicBrainz + Last.fm)
# ---------------------------------------------------------------------------


@app.get("/api/enrichment/status", response_model=EnrichmentProgressResponse)
def get_enrichment_status() -> Dict[str, Any]:
    """Obtiene el estado en tiempo real mediante snapshot IPC (<0.2ms)."""
    max_age = None if worker_supervisor.is_worker_alive() else 15.0
    telemetry = read_telemetry("enrichment", max_age_sec=max_age)
    if telemetry:
        return telemetry
    return enrichment_orchestrator.get_status()


@app.post("/api/enrichment/start", response_model=EnrichmentProgressResponse)
def start_enrichment(req: EnrichmentStartRequest) -> Dict[str, Any]:
    """Inicia el proceso de enriquecimiento online en el Worker."""
    res = worker_supervisor.dispatch_command_and_wait(
        "enrichment.start",
        {
            "mode": req.mode,
            "max_tracks": req.max_tracks,
            "override_genre": req.override_genre,
            "override_year": req.override_year,
        },
    )
    if res:
        return res
    return read_telemetry("enrichment") or enrichment_orchestrator.get_status()


@app.post("/api/enrichment/pause", response_model=EnrichmentProgressResponse)
def pause_enrichment() -> Dict[str, Any]:
    res = worker_supervisor.dispatch_command_and_wait("enrichment.pause", {})
    if res:
        return res
    return read_telemetry("enrichment") or enrichment_orchestrator.pause_enrichment()


@app.post("/api/enrichment/resume", response_model=EnrichmentProgressResponse)
def resume_enrichment() -> Dict[str, Any]:
    res = worker_supervisor.dispatch_command_and_wait("enrichment.resume", {})
    if res:
        return res
    return read_telemetry("enrichment") or enrichment_orchestrator.resume_enrichment()


@app.post("/api/enrichment/stop", response_model=EnrichmentProgressResponse)
def stop_enrichment() -> Dict[str, Any]:
    res = worker_supervisor.dispatch_command_and_wait("enrichment.stop", {}, timeout_sec=1.5)
    if res:
        return res
    return read_telemetry("enrichment") or enrichment_orchestrator.stop_enrichment()


@app.post("/api/tracks/{track_id}/enrich", response_model=TrackDetailResponse)
async def enrich_single_track(
    track_id: int,
    override_genre: bool = Query(default=False),
    override_year: bool = Query(default=False),
) -> Dict[str, Any]:
    """Enriquece una canción puntual de forma inmediata para el TrackInspectorPanel."""
    result = await enrichment_orchestrator.enrich_single_track(
        track_id=track_id,
        override_genre=override_genre,
        override_year=override_year,
    )
    if not result:
        raise HTTPException(status_code=404, detail="Canción no encontrada para enriquecimiento.")
    return result


@app.get("/api/settings/lastfm")
def get_lastfm_setting() -> Dict[str, Any]:
    """Obtiene el estado de configuración y resumen de Last.fm."""
    key = lastfm_scrobble_service.get_api_key()
    username = lastfm_scrobble_service.get_username()
    masked = f"{key[:4]}...{key[-4:]}" if len(key) >= 10 else ("Configurada" if key else "")
    traza_enabled = traza_sync_service.is_configured()
    return {
        "has_key": bool(key),
        "key_masked": masked,
        "username": username,
        "has_username": bool(username),
        "traza_enabled": traza_enabled,
        "traza_url": traza_sync_service.get_api_url() if traza_enabled else "",
        "summary": get_lastfm_summary(),
    }


@app.post("/api/settings/lastfm")
def update_lastfm_setting(payload: LastFmConfigUpdateRequest) -> Dict[str, Any]:
    """Guarda o actualiza la API Key y el usuario de Last.fm en SQLite app_settings."""
    if payload.api_key is not None:
        set_app_setting("lastfm_api_key", payload.api_key.strip())
    if payload.username is not None:
        set_app_setting("lastfm_username", payload.username.strip())

    key = lastfm_scrobble_service.get_api_key()
    username = lastfm_scrobble_service.get_username()
    masked = f"{key[:4]}...{key[-4:]}" if len(key) >= 10 else ("Configurada" if key else "")
    traza_enabled = traza_sync_service.is_configured()
    return {
        "status": "ok",
        "has_key": bool(key),
        "key_masked": masked,
        "username": username,
        "has_username": bool(username),
        "traza_enabled": traza_enabled,
        "traza_url": traza_sync_service.get_api_url() if traza_enabled else "",
        "summary": get_lastfm_summary(),
    }


def _build_traza_settings_payload() -> Dict[str, Any]:
    url = traza_sync_service.get_api_url()
    token = traza_sync_service.get_api_token()
    masked = f"{token[:6]}...{token[-4:]}" if len(token) >= 12 else ("Configurado" if token else "")
    return {
        "is_configured": traza_sync_service.is_configured(),
        "url": url,
        "has_token": bool(token),
        "token_masked": masked,
        "summary": get_traza_sync_summary(),
    }


@app.get("/api/settings/traza")
def get_traza_setting() -> Dict[str, Any]:
    """Obtiene el estado de configuración y resumen de sincronización con Traza."""
    return _build_traza_settings_payload()


@app.post("/api/settings/traza")
def update_traza_setting(payload: TrazaConfigUpdateRequest) -> Dict[str, Any]:
    """Guarda o actualiza la URL y el token de la API externa de Traza en SQLite app_settings."""
    if payload.url is not None:
        set_app_setting("traza_api_url", payload.url.strip().rstrip("/"))
    if payload.token is not None:
        set_app_setting("traza_api_token", payload.token.strip())
    res = _build_traza_settings_payload()
    res["status"] = "ok"
    return res


@app.post("/api/traza/test")
async def test_traza_connection(payload: Optional[TrazaTestRequest] = None) -> Dict[str, Any]:
    """Prueba la conexión con Traza (/api/v1/music/status)."""
    if payload and payload.url:
        _validate_http_url(payload.url, "Traza")
    try:
        return await traza_sync_service.test_connection(
            url=payload.url if payload else None,
            token=payload.token if payload else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"No se pudo conectar con Traza: {exc}") from exc


@app.post("/api/traza/features/push")
async def push_traza_features_endpoint(
    force_all: bool = Query(default=False),
) -> Dict[str, Any]:
    """Envía por lotes las features acústicas y líricas calculadas por Sonic Anima hacia Traza."""
    try:
        return await traza_sync_service.push_pending_features_to_traza(force_all=force_all)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Error enviando features a Traza: {exc}") from exc


# ---------------------------------------------------------------------------
# SINCRONIZACIÓN E INGESTA DE SCROBBLES LAST.FM (TASK-016)
# ---------------------------------------------------------------------------


@app.get("/api/lastfm/sync/status", response_model=LastFmSyncStatusResponse)
def get_lastfm_sync_status() -> Dict[str, Any]:
    """Devuelve el progreso en tiempo real de la sincronización de Last.fm."""
    if lastfm_sync_orchestrator.is_active:
        return lastfm_sync_orchestrator.get_status()
    telemetry = read_telemetry("lastfm_sync", max_age_sec=3.5)
    if telemetry and telemetry.get("state") in ("RUNNING", "PAUSED"):
        return telemetry
    return lastfm_sync_orchestrator.get_status()


@app.post("/api/lastfm/sync/start", response_model=LastFmSyncStatusResponse)
def start_lastfm_sync(req: LastFmSyncStartRequest) -> Dict[str, Any]:
    """Inicia la sincronización del historial de reproducciones de Last.fm."""
    try:
        return lastfm_sync_orchestrator.start_sync(
            mode=req.mode,
            relink_existing=req.relink_existing,
            months=req.months,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/lastfm/sync/pause", response_model=LastFmSyncStatusResponse)
def pause_lastfm_sync() -> Dict[str, Any]:
    return lastfm_sync_orchestrator.pause_sync()


@app.post("/api/lastfm/sync/resume", response_model=LastFmSyncStatusResponse)
def resume_lastfm_sync() -> Dict[str, Any]:
    return lastfm_sync_orchestrator.resume_sync()


@app.post("/api/lastfm/sync/stop", response_model=LastFmSyncStatusResponse)
def stop_lastfm_sync() -> Dict[str, Any]:
    return lastfm_sync_orchestrator.stop_sync()


@app.post("/api/lastfm/sync/relink", response_model=LastFmSyncStatusResponse)
def relink_lastfm_local_tracks() -> Dict[str, Any]:
    """Re-vincula scrobbles huérfanos contra el catálogo local y recalcula estadísticas."""
    try:
        return lastfm_sync_orchestrator.relink_only()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# PLEX MEDIA SERVER: ESTRELLAS (1-5★) Y TELEMETRÍA LOCAL (TASK-039)
# ---------------------------------------------------------------------------


def _build_plex_settings_payload() -> Dict[str, Any]:
    mode = plex_rating_service.get_source_mode()
    server_url = plex_rating_service.get_server_url()
    token = plex_rating_service.get_token()
    db_path = plex_rating_service.get_db_path()
    masked = f"{token[:4]}...{token[-4:]}" if len(token) >= 10 else ("Configurado" if token else "")
    return {
        "source_mode": mode,
        "server_url": server_url,
        "has_token": bool(token),
        "token_masked": masked,
        "db_path": db_path,
        "is_configured": plex_rating_service.is_configured(mode),
        "summary": get_plex_summary(),
    }


@app.get("/api/settings/plex")
def get_plex_setting() -> Dict[str, Any]:
    """Obtiene el estado de configuración y resumen de valoraciones de Plex."""
    return _build_plex_settings_payload()


@app.post("/api/settings/plex")
def update_plex_setting(payload: PlexConfigUpdateRequest) -> Dict[str, Any]:
    """Guarda o actualiza el modo, URL, X-Plex-Token o ruta SQLite de Plex en app_settings."""
    if payload.source_mode is not None:
        set_app_setting("plex_source_mode", payload.source_mode)
    if payload.server_url is not None:
        set_app_setting("plex_server_url", payload.server_url.strip().rstrip("/"))
    if payload.token is not None:
        set_app_setting("plex_token", payload.token.strip())
    if payload.db_path is not None:
        set_app_setting("plex_db_path", payload.db_path.strip().strip('"'))

    res = _build_plex_settings_payload()
    res["status"] = "ok"
    return res


@app.post("/api/plex/test")
async def test_plex_connection(payload: Optional[PlexTestRequest] = None) -> Dict[str, Any]:
    """Prueba la conexión con Plex (API HTTP o SQLite read-only) sin guardar o con valores guardados."""
    if payload and payload.server_url:
        _validate_http_url(payload.server_url, "Plex")
    if payload and payload.db_path and str(payload.db_path).strip():
        db_lower = str(payload.db_path).strip().lower()
        if not db_lower.endswith((".db", ".sqlite", ".sqlite3")):
            raise HTTPException(
                status_code=400,
                detail="La ruta de la base de datos SQLite de Plex debe terminar en .db, .sqlite o .sqlite3.",
            )
    try:
        return await plex_rating_service.test_connection(
            source_mode=payload.source_mode if payload else None,
            server_url=payload.server_url if payload else None,
            token=payload.token if payload else None,
            db_path=payload.db_path if payload else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"No se pudo conectar con Plex: {exc}") from exc


@app.get("/api/plex/sync/status", response_model=PlexSyncStatusResponse)
def get_plex_sync_status() -> Dict[str, Any]:
    """Devuelve el estado en tiempo real de la sincronización de estrellas de Plex."""
    if plex_sync_orchestrator.is_active:
        return plex_sync_orchestrator.get_status()
    telemetry = read_telemetry("plex_sync", max_age_sec=3.5)
    if telemetry and telemetry.get("state") == "RUNNING":
        return telemetry
    return plex_sync_orchestrator.get_status()


@app.post("/api/plex/sync/start", response_model=PlexSyncStatusResponse)
def start_plex_sync(req: Optional[PlexSyncStartRequest] = None) -> Dict[str, Any]:
    """Inicia la importación de valoraciones por estrellas (1-5★) desde Plex."""
    try:
        return plex_sync_orchestrator.start_sync(source_mode=req.source_mode if req else None)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/plex/sync/stop", response_model=PlexSyncStatusResponse)
def stop_plex_sync() -> Dict[str, Any]:
    return plex_sync_orchestrator.stop_sync()


@app.post("/api/plex/sync/relink", response_model=PlexSyncStatusResponse)
def relink_plex_local_tracks() -> Dict[str, Any]:
    """Re-vincula valoraciones de Plex guardadas contra las pistas actuales de la librería."""
    try:
        return plex_sync_orchestrator.relink_only()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.put("/api/tracks/{track_id}/rating", response_model=TrackRatingUpdateResponse)
async def update_track_rating_endpoint(
    track_id: int,
    payload: TrackRatingUpdateRequest,
) -> Dict[str, Any]:
    """Establece o limpia la valoración (0..5★) en SQLite local y sincroniza con Plex vía PUT /:/rate."""
    try:
        res = await plex_rating_service.set_track_rating(track_id, payload.user_rating)
        invalidate_recommendations_caches(include_acoustic=False)
        await asyncio.to_thread(update_rag_cache_track_rating, track_id, res["user_rating"])
        return res
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/settings/folders")
def get_folders_settings() -> Dict[str, Any]:
    return {
        "last_folder_path": get_last_analyzed_folder(),
        "recent_folders": get_recent_folders(),
    }


@app.post("/api/settings/folders")
def save_last_folder(payload: Dict[str, str]) -> Dict[str, Any]:
    folder = payload.get("folder_path", "").strip()
    if folder:
        set_app_setting("last_folder_path", folder)
    return {
        "last_folder_path": get_last_analyzed_folder(),
        "recent_folders": get_recent_folders(),
    }


@app.delete("/api/database")
@app.post("/api/database/clear")
def clear_music_database(request: Request) -> Dict[str, Any]:
    """Elimina todos los datos de la base de datos de música y reinicia el estado."""
    _require_destructive_confirmation(request)
    active_jobs: List[str] = []
    # Verificar telemetría del worker
    for ch, active_states in (
        ("pipeline", ("RUNNING", "PAUSED", "STOPPING")),
        ("analysis", ("RUNNING", "SCANNING", "PAUSED", "STOPPING")),
        ("enrichment", ("RUNNING", "PAUSED", "STOPPING")),
        ("lastfm_sync", ("RUNNING", "PAUSED", "STOPPING")),
        ("plex_sync", ("RUNNING", "PAUSED", "STOPPING")),
    ):
        t = read_telemetry(ch, max_age_sec=3.5) or {}
        if t.get("state") in active_states:
            active_jobs.append(ch)
    for ch in ("precompute", "constellations_sweep"):
        t = read_telemetry(ch, max_age_sec=3.5) or {}
        if t.get("is_active"):
            active_jobs.append(ch)
    for ch in ("lyrics_capture", "lyrics_llm", "album_lyrics_llm"):
        t = read_telemetry(ch, max_age_sec=3.5) or {}
        if t.get("is_running"):
            active_jobs.append(ch)
    # Verificar orquestadores en el proceso web
    if analysis_orchestrator.is_active and "analysis" not in active_jobs:
        active_jobs.append("analysis")
    if getattr(lastfm_sync_orchestrator, "is_active", False):
        active_jobs.append("lastfm_sync")
    if getattr(plex_sync_orchestrator, "is_active", False):
        active_jobs.append("plex_sync")
    if getattr(lastfm_graph_sync_orchestrator, "is_running", False) or getattr(lastfm_graph_sync_orchestrator, "is_active", False):
        active_jobs.append("lastfm_graph_sync")
    if getattr(new_releases_sync_orchestrator, "is_running", False):
        active_jobs.append("new_releases_sync")
    if (genre_taxonomy_orchestrator.get_status(include_summary=False) or {}).get("is_running"):
        active_jobs.append("genre_taxonomy")
    if (lyrics_orchestrator.get_status() or {}).get("is_running"):
        active_jobs.append("lyrics_capture")
    if (lyrics_llm_orchestrator.get_status() or {}).get("is_running"):
        active_jobs.append("lyrics_llm")
    if (album_lyrics_llm_orchestrator.get_status() or {}).get("is_running"):
        active_jobs.append("album_lyrics_llm")

    if active_jobs:
        raise HTTPException(
            status_code=409,
            detail=(
                "No se puede borrar la base de datos mientras hay procesos activos: "
                + ", ".join(sorted(set(active_jobs)))
                + ". Detenlos primero."
            ),
        )
    if artwork_precache_orchestrator.is_active:
        artwork_precache_orchestrator.stop()
    counts = clear_database()
    reset_artwork_cache_on_db_clear()
    invalidate_experiments_cache()
    invalidate_rag_cache_for_db()
    invalidate_recommendations_caches()
    clear_waveform_mem_cache()
    clear_constellation_caches()
    worker_supervisor.dispatch_command_and_wait("analysis.reset", {})
    analysis_orchestrator.reset()
    return {
        "status": "ok",
        "message": "Base de datos borrada con éxito.",
        "library_counts": counts,
    }


# ---------------------------------------------------------------------------
# LABORATORIO ACÚSTICO / AUDIO-LLM (TASK-022: QWEN2-AUDIO / MOSS / DSP)
# ---------------------------------------------------------------------------

@app.get("/api/audio-lab/status", response_model=AudioLabStatusResponse)
def get_audio_lab_status() -> AudioLabStatusResponse:
    """Retorna el estado de carga del modelo, GPU y telemetría de VRAM."""
    return audio_llm_service.get_status()


@app.post("/api/audio-lab/load")
def load_audio_lab_model(req: AudioLabLoadRequest) -> Dict[str, Any]:
    """Inicia la carga asíncrona del modelo Audio-LLM seleccionado en la GPU."""
    return audio_llm_service.load_model_async(model_id=req.model_id, precision=req.precision)


@app.post("/api/audio-lab/unload")
def unload_audio_lab_model() -> Dict[str, Any]:
    """Descarga el modelo de la VRAM y llama a torch.cuda.empty_cache()."""
    return audio_llm_service.unload_model()


@app.get("/api/audio-lab/tracks/search", response_model=List[TrackSearchResultItem])
def search_audio_lab_tracks(
    q: str = Query(default="", description="Término de búsqueda (título, artista, álbum)"),
    limit: int = Query(default=25, ge=1, le=100),
) -> List[TrackSearchResultItem]:
    """Búsqueda ultra-rápida de pistas en SQLite para experimentar en el laboratorio."""
    raw = search_tracks_simple(query=q, limit=limit)
    return [TrackSearchResultItem(**item) for item in raw]


@app.post("/api/audio-lab/query", response_model=AudioLabQueryResponse)
def query_audio_lab(req: AudioLabQueryRequest) -> AudioLabQueryResponse:
    """Interroga interactivamente un fragmento de audio con el Audio-LLM o motor DSP."""
    try:
        return audio_llm_service.query(
            track_id=req.track_id,
            model_id=req.model_id,
            preset=req.preset,
            custom_prompt=req.custom_prompt,
            start_sec=req.start_sec,
            duration_sec=req.duration_sec,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            allow_simulation=req.allow_simulation,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error durante la inferencia: {str(exc)}") from exc


@app.post("/api/audio-lab/save-tags")
def save_audio_lab_tags(req: AudioLabSaveTagsRequest) -> Dict[str, Any]:
    """Guarda las etiquetas y el veredicto del LLM en la base de datos SQLite."""
    try:
        save_audio_llm_tags(
            track_id=req.track_id,
            tags=req.tags,
            primary_genre=req.primary_genre,
            subgenres=req.subgenres,
            critique_summary=req.critique_summary,
            full_response=req.full_response,
            model_id=req.model_id,
        )
        return {
            "status": "ok",
            "message": f"Se han guardado {len(req.tags)} tags en la pista {req.track_id}.",
            "track_id": req.track_id,
            "tags_saved": req.tags,
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error al guardar tags: {str(exc)}") from exc


# ---------------------------------------------------------------------------
# Endpoints de Letras, Temas Jerárquicos, LLM Local y Chatbot RAG
# ---------------------------------------------------------------------------


_BACKEND_HOST_INFO: Optional[Tuple[str, str]] = None


def _get_backend_host_info() -> Tuple[str, str]:
    """Devuelve (hostname, ip_lan) del equipo donde corre este proceso backend."""
    global _BACKEND_HOST_INFO
    if _BACKEND_HOST_INFO is not None:
        return _BACKEND_HOST_INFO

    host_name = ""
    try:
        host_name = socket.gethostname() or ""
    except Exception:
        host_name = ""

    host_ip = ""
    sock = None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        candidate = sock.getsockname()[0]
        if candidate and not candidate.startswith("127."):
            host_ip = candidate
    except Exception:
        pass
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    if not host_ip and host_name:
        try:
            candidate = socket.gethostbyname(host_name)
            if candidate and not candidate.startswith("127."):
                host_ip = candidate
        except Exception:
            pass

    _BACKEND_HOST_INFO = (host_name, host_ip)
    return _BACKEND_HOST_INFO


def _probe_settings_llm_server(base_url: str, use_cache: bool) -> Tuple[bool, List[str], str]:
    if probe_ollama_server is not _DEFAULT_PROBE_OLLAMA_SERVER:
        reachable, models = probe_ollama_server(base_url, use_cache)
        return reachable, models, base_url
    return probe_local_llm_server(base_url, use_cache=use_cache)


async def _build_lyrics_settings_response(settings: Dict[str, Any], use_cache: bool) -> Dict[str, Any]:
    reachable, models, active_url = await asyncio.to_thread(
        _probe_settings_llm_server, settings["ollama_base_url"], use_cache
    )
    if reachable:
        if active_url:
            cur_host = (urlparse(settings["ollama_base_url"]).hostname or "").lower()
            act_host = (urlparse(active_url).hostname or "").lower()
            if settings.get("llm_backend") == "auto" or (cur_host and cur_host == act_host):
                settings["ollama_base_url"] = active_url
        if models:
            settings["ollama_model"] = _pick_server_model(None, settings["ollama_model"], models)
    host_name, host_ip = _get_backend_host_info()
    vram_tel = await asyncio.to_thread(get_vram_telemetry)
    return {
        **settings,
        "ollama_reachable": reachable,
        "ollama_available_models": models,
        "vram_telemetry": vram_tel,
        "backend_hostname": host_name,
        "backend_host_ip": host_ip,
        "extra_llm_endpoints": get_extra_llm_endpoints(),
    }


@app.get("/api/settings/lyrics", response_model=LyricsSettingsResponse)
async def get_lyrics_settings_endpoint(refresh: bool = Query(default=False)) -> Dict[str, Any]:
    settings = dict(await asyncio.to_thread(get_lyrics_settings))
    return await _build_lyrics_settings_response(settings, use_cache=not refresh)


@app.post("/api/settings/lyrics", response_model=LyricsSettingsResponse)
async def update_lyrics_settings_endpoint(payload: LyricsSettingsUpdateRequest) -> Dict[str, Any]:
    settings = dict(
        await asyncio.to_thread(
            update_lyrics_settings,
            llm_backend=payload.llm_backend,
            ollama_base_url=payload.ollama_base_url,
            ollama_model=payload.ollama_model,
            context_window=payload.context_window,
            llm_api_key=payload.llm_api_key,
            genius_access_token=payload.genius_access_token,
        )
    )
    return await _build_lyrics_settings_response(settings, use_cache=False)


@app.get("/api/lyrics/summary", response_model=LyricsLibrarySummary)
def get_lyrics_summary_endpoint() -> Dict[str, Any]:
    return get_lyrics_library_summary()


@app.post("/api/lyrics/capture/start", response_model=LyricsCaptureStatusResponse)
def start_lyrics_capture_endpoint(payload: LyricsCaptureStartRequest) -> Dict[str, Any]:
    return lyrics_orchestrator.start(
        limit=payload.limit,
        use_lrclib=payload.use_lrclib,
        include_not_found=payload.include_not_found,
        include_instrumental=payload.include_instrumental,
        force=payload.force,
        track_ids=payload.track_ids,
        chain_llm=payload.chain_llm,
        llm_backend=payload.llm_backend,
        llm_model_name=payload.llm_model_name,
        llm_force=payload.llm_force,
        auto_cluster_topics=payload.auto_cluster_topics,
        include_albums=payload.include_albums,
        album_limit=payload.album_limit,
    )


@app.post("/api/lyrics/capture/pause", response_model=LyricsCaptureStatusResponse)
def pause_lyrics_capture_endpoint() -> Dict[str, Any]:
    local_st = lyrics_orchestrator.get_status()
    if not local_st.get("is_running"):
        telemetry = read_telemetry("lyrics_capture", max_age_sec=3.5)
        if telemetry and telemetry.get("is_running"):
            worker_supervisor.dispatch_command_and_wait("pipeline.pause", {})
            return read_telemetry("lyrics_capture", max_age_sec=3.5) or telemetry
    return lyrics_orchestrator.pause()


@app.post("/api/lyrics/capture/resume", response_model=LyricsCaptureStatusResponse)
def resume_lyrics_capture_endpoint() -> Dict[str, Any]:
    local_st = lyrics_orchestrator.get_status()
    if not local_st.get("is_running"):
        telemetry = read_telemetry("lyrics_capture", max_age_sec=3.5)
        if telemetry and telemetry.get("is_running"):
            worker_supervisor.dispatch_command_and_wait("pipeline.resume", {})
            return read_telemetry("lyrics_capture", max_age_sec=3.5) or telemetry
    return lyrics_orchestrator.resume()


@app.post("/api/lyrics/capture/stop", response_model=LyricsCaptureStatusResponse)
def stop_lyrics_capture_endpoint() -> Dict[str, Any]:
    local_st = lyrics_orchestrator.get_status()
    if not local_st.get("is_running"):
        telemetry = read_telemetry("lyrics_capture", max_age_sec=3.5)
        if telemetry and telemetry.get("is_running"):
            worker_supervisor.dispatch_command_and_wait("pipeline.stop", {}, timeout_sec=1.5)
            return read_telemetry("lyrics_capture", max_age_sec=3.5) or telemetry
    return lyrics_orchestrator.stop()


@app.get("/api/lyrics/capture/status", response_model=LyricsCaptureStatusResponse)
def get_lyrics_capture_status_endpoint() -> Dict[str, Any]:
    local_st = lyrics_orchestrator.get_status()
    if local_st.get("is_running"):
        return local_st
    telemetry = read_telemetry("lyrics_capture", max_age_sec=3.5)
    if telemetry and telemetry.get("is_running"):
        return telemetry
    return local_st


@app.post("/api/tracks/{track_id}/lyrics/capture", response_model=TrackLyricsDetailResponse)
async def capture_single_track_lyrics_endpoint(track_id: int) -> Dict[str, Any]:
    await lyrics_orchestrator.capture_single_track(track_id=track_id, use_lrclib=True)
    detail = fetch_track_lyrics_detail(track_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Pista no encontrada.")
    return detail


@app.post("/api/lyrics/llm/start", response_model=LyricsLLMStatusResponse)
def start_lyrics_llm_endpoint(payload: LyricsLLMStartRequest) -> Dict[str, Any]:
    return lyrics_llm_orchestrator.start(
        limit=payload.limit,
        backend=payload.backend,
        model_name=payload.model_name,
        force=payload.force,
        auto_cluster_topics=payload.auto_cluster_topics,
        track_ids=payload.track_ids,
        include_albums=payload.include_albums,
        album_limit=payload.album_limit,
    )


@app.post("/api/lyrics/llm/pause", response_model=LyricsLLMStatusResponse)
def pause_lyrics_llm_endpoint() -> Dict[str, Any]:
    local_st = lyrics_llm_orchestrator.get_status()
    if not local_st.get("is_running"):
        telemetry = read_telemetry("lyrics_llm", max_age_sec=3.5)
        if telemetry and telemetry.get("is_running"):
            worker_supervisor.dispatch_command_and_wait("pipeline.pause", {})
            return read_telemetry("lyrics_llm", max_age_sec=3.5) or telemetry
    return lyrics_llm_orchestrator.pause()


@app.post("/api/lyrics/llm/resume", response_model=LyricsLLMStatusResponse)
def resume_lyrics_llm_endpoint() -> Dict[str, Any]:
    local_st = lyrics_llm_orchestrator.get_status()
    if not local_st.get("is_running"):
        telemetry = read_telemetry("lyrics_llm", max_age_sec=3.5)
        if telemetry and telemetry.get("is_running"):
            worker_supervisor.dispatch_command_and_wait("pipeline.resume", {})
            return read_telemetry("lyrics_llm", max_age_sec=3.5) or telemetry
    return lyrics_llm_orchestrator.resume()


@app.post("/api/lyrics/llm/stop", response_model=LyricsLLMStatusResponse)
def stop_lyrics_llm_endpoint() -> Dict[str, Any]:
    local_st = lyrics_llm_orchestrator.get_status()
    if not local_st.get("is_running"):
        telemetry = read_telemetry("lyrics_llm", max_age_sec=3.5)
        if telemetry and telemetry.get("is_running"):
            worker_supervisor.dispatch_command_and_wait("pipeline.stop", {}, timeout_sec=1.5)
            return read_telemetry("lyrics_llm", max_age_sec=3.5) or telemetry
    return lyrics_llm_orchestrator.stop()


@app.get("/api/lyrics/llm/status", response_model=LyricsLLMStatusResponse)
def get_lyrics_llm_status_endpoint() -> Dict[str, Any]:
    local_st = lyrics_llm_orchestrator.get_status()
    if local_st.get("is_running"):
        return local_st
    telemetry = read_telemetry("lyrics_llm", max_age_sec=3.5)
    if telemetry and telemetry.get("is_running"):
        return telemetry
    return local_st


@app.post("/api/lyrics/albums/llm/start", response_model=AlbumLyricsLLMStatusResponse)
def start_album_lyrics_llm_endpoint(payload: AlbumLyricsLLMStartRequest) -> Dict[str, Any]:
    return album_lyrics_llm_orchestrator.start(
        limit=payload.limit,
        backend=payload.backend,
        model_name=payload.model_name,
        force=payload.force,
        artist=payload.artist,
        album=payload.album,
    )


@app.post("/api/lyrics/albums/llm/pause", response_model=AlbumLyricsLLMStatusResponse)
def pause_album_lyrics_llm_endpoint() -> Dict[str, Any]:
    local_st = album_lyrics_llm_orchestrator.get_status()
    if not local_st.get("is_running"):
        telemetry = read_telemetry("album_lyrics_llm", max_age_sec=3.5)
        if telemetry and telemetry.get("is_running"):
            worker_supervisor.dispatch_command_and_wait("pipeline.pause", {})
            return read_telemetry("album_lyrics_llm", max_age_sec=3.5) or telemetry
    return album_lyrics_llm_orchestrator.pause()


@app.post("/api/lyrics/albums/llm/resume", response_model=AlbumLyricsLLMStatusResponse)
def resume_album_lyrics_llm_endpoint() -> Dict[str, Any]:
    local_st = album_lyrics_llm_orchestrator.get_status()
    if not local_st.get("is_running"):
        telemetry = read_telemetry("album_lyrics_llm", max_age_sec=3.5)
        if telemetry and telemetry.get("is_running"):
            worker_supervisor.dispatch_command_and_wait("pipeline.resume", {})
            return read_telemetry("album_lyrics_llm", max_age_sec=3.5) or telemetry
    return album_lyrics_llm_orchestrator.resume()


@app.post("/api/lyrics/albums/llm/stop", response_model=AlbumLyricsLLMStatusResponse)
def stop_album_lyrics_llm_endpoint() -> Dict[str, Any]:
    local_st = album_lyrics_llm_orchestrator.get_status()
    if not local_st.get("is_running"):
        telemetry = read_telemetry("album_lyrics_llm", max_age_sec=3.5)
        if telemetry and telemetry.get("is_running"):
            worker_supervisor.dispatch_command_and_wait("pipeline.stop", {}, timeout_sec=1.5)
            return read_telemetry("album_lyrics_llm", max_age_sec=3.5) or telemetry
    return album_lyrics_llm_orchestrator.stop()


@app.get("/api/lyrics/albums/llm/status", response_model=AlbumLyricsLLMStatusResponse)
def get_album_lyrics_llm_status_endpoint() -> Dict[str, Any]:
    local_st = album_lyrics_llm_orchestrator.get_status()
    if local_st.get("is_running"):
        return local_st
    telemetry = read_telemetry("album_lyrics_llm", max_age_sec=3.5)
    if telemetry and telemetry.get("is_running"):
        return telemetry
    return local_st


@app.get("/api/lyrics/albums", response_model=LyricAlbumsListResponse)
def list_lyric_albums_endpoint(
    q: str = Query(default=""),
    macro_theme_id: Optional[int] = Query(default=None),
    macro_genre_id: Optional[int] = Query(default=None),
    min_rating: Optional[float] = Query(default=None, ge=0.0, le=5.0),
    max_rating: Optional[float] = Query(default=None, ge=0.0, le=5.0),
    min_plays: Optional[int] = Query(default=None, ge=0),
    max_plays: Optional[int] = Query(default=None, ge=0),
    min_added_date: Optional[str] = Query(default=None),
    max_added_date: Optional[str] = Query(default=None),
    sort_by: str = Query(default="plays"),
    sort_dir: Optional[str] = Query(default=None),
    limit: int = Query(default=60, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    return fetch_lyric_albums(
        query=q,
        macro_theme_id=macro_theme_id,
        macro_genre_id=macro_genre_id,
        min_rating=min_rating,
        max_rating=max_rating,
        min_plays=min_plays,
        max_plays=max_plays,
        min_added_date=min_added_date,
        max_added_date=max_added_date,
        sort_by=sort_by,
        sort_dir=sort_dir,
        limit=limit,
        offset=offset,
    )


@app.get("/api/lyrics/albums/{album_id}", response_model=LyricAlbumProfileItem)
def get_lyric_album_detail_endpoint(album_id: int) -> Dict[str, Any]:
    album = get_lyric_album_by_id(album_id)
    if not album:
        raise HTTPException(status_code=404, detail="Álbum analizado no encontrado.")
    return album


@app.post("/api/lyrics/albums/{album_id}/analyze", response_model=LyricAlbumProfileItem)
async def analyze_single_album_lyrics_endpoint(
    album_id: int,
    backend: str = Query(default="auto"),
    model_name: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    existing = await asyncio.to_thread(get_lyric_album_by_id, album_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Álbum no encontrado.")
    try:
        updated = await asyncio.to_thread(
            album_lyrics_llm_orchestrator.analyze_single_album,
            album_id,
            backend,
            model_name,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(
            status_code=400,
            detail="El álbum no tiene al menos 2 pistas con letra válida para analizar.",
        )
    return updated


@app.post("/api/lyrics/albums/{album_id}/reprocess-tracks", response_model=AlbumReprocessTracksResponse)
async def reprocess_album_tracks_lyrics_endpoint(
    album_id: int,
    backend: str = Query(default="auto"),
    model_name: Optional[str] = Query(default=None),
    reanalyze_album: bool = Query(default=False),
    analyze_album_first: bool = Query(default=False),
    use_album_context: bool = Query(default=True),
) -> Dict[str, Any]:
    album = await asyncio.to_thread(get_lyric_album_by_id, album_id)
    if not album:
        raise HTTPException(status_code=404, detail="Álbum no encontrado.")

    local_st = lyrics_llm_orchestrator.get_status()
    if not local_st.get("is_running"):
        telemetry = await asyncio.to_thread(read_telemetry, "lyrics_llm", 3.5)
        if telemetry and telemetry.get("is_running"):
            raise HTTPException(
                status_code=409,
                detail="El Pipeline Maestro está ejecutando un análisis LLM en este momento; espera a que termine o páusalo antes de encolar las canciones del álbum.",
            )

    if analyze_album_first and use_album_context:
        try:
            await asyncio.to_thread(
                album_lyrics_llm_orchestrator.analyze_single_album,
                album_id,
                backend,
                model_name,
            )
            album = await asyncio.to_thread(get_lyric_album_by_id, album_id) or album
        except Exception:
            # Si falla el perfil previo, continuar con el reprocesado de pistas sin abortar
            pass

    track_ids = [
        int(t["track_id"])
        for t in (album.get("tracks") or [])
        if int(t.get("track_id") or 0) > 0
    ]
    album_name = str(album.get("album_name") or "")
    artist_name = str(album.get("artist_name") or "")
    try:
        res = await asyncio.to_thread(
            lyrics_llm_orchestrator.enqueue_tracks,
            track_ids,
            backend,
            model_name,
            True,
            False,
            f"«{album_name}»" if album_name else "",
            int(album["id"]) if reanalyze_album else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "album_id": int(album["id"]),
        "album_name": album_name,
        "artist_name": artist_name,
        "queued_count": int(res.get("queued_count") or 0),
        "already_queued_count": int(res.get("already_queued_count") or 0),
        "skipped_no_lyrics": int(res.get("skipped_no_lyrics") or 0),
        "appended_to_running": bool(res.get("appended_to_running")),
        "reanalyze_album": bool(reanalyze_album),
        "llm_status": res["status"],
    }


@app.post("/api/lyrics/topics/rebuild")
async def rebuild_lyrics_topics_endpoint() -> Dict[str, Any]:
    count = await asyncio.to_thread(rebuild_topic_clusters)
    return {"status": "ok", "clustered_topics": count}


@app.post("/api/tracks/{track_id}/lyrics/analyze", response_model=TrackLyricsDetailResponse)
async def analyze_single_track_lyrics_endpoint(
    track_id: int,
    backend: str = Query(default="auto"),
    model_name: Optional[str] = Query(default=None),
    use_album_context: bool = Query(default=True),
) -> Dict[str, Any]:
    detail = await asyncio.to_thread(fetch_track_lyrics_detail, track_id)
    if not detail or not detail.get("plain_lyrics"):
        raise HTTPException(status_code=400, detail="Primero debes capturar la letra de esta pista.")
    try:
        await asyncio.to_thread(
            lyrics_llm_orchestrator.analyze_single_track,
            track_id,
            backend,
            model_name,
            False,
            use_album_context,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    updated = await asyncio.to_thread(fetch_track_lyrics_detail, track_id)
    if not updated:
        raise HTTPException(status_code=404, detail="Pista no encontrada.")
    return updated


@app.get("/api/tracks/{track_id}/lyrics", response_model=TrackLyricsDetailResponse)
def get_track_lyrics_endpoint(track_id: int) -> Dict[str, Any]:
    detail = fetch_track_lyrics_detail(track_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Pista no encontrada.")
    return detail


@app.get("/api/tracks/{track_id}/lyrics/genius-lookup", response_model=GeniusLookupResponse)
async def lookup_track_genius_endpoint(track_id: int) -> Dict[str, Any]:
    """Localiza la URL oficial de la canción en api.genius.com (si hay token) o devuelve búsqueda directa."""
    track = await asyncio.to_thread(fetch_track_by_id, track_id)
    if not track:
        raise HTTPException(status_code=404, detail="Pista no encontrada.")
    return await lookup_genius_song_metadata(
        artist=str(track.get("artist") or ""),
        title=str(track.get("title") or ""),
        track_id=track_id,
    )


@app.put("/api/tracks/{track_id}/lyrics", response_model=TrackLyricsDetailResponse)
async def save_manual_track_lyrics_endpoint(
    track_id: int,
    payload: ManualLyricsUpdateRequest,
) -> Dict[str, Any]:
    """Guarda o edita manualmente la letra de una pista (con limpieza inteligente de Genius)."""
    try:
        save_result = await asyncio.to_thread(
            save_manual_track_lyrics,
            track_id=track_id,
            lyrics_text=payload.lyrics_text,
            clean_genius_noise=payload.clean_genius_noise,
            language=payload.language,
            save_sidecar=payload.save_sidecar,
            embed_in_file=payload.embed_in_file,
            mark_instrumental=payload.mark_instrumental,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    invalidate_rag_cache_for_db()
    updated = await asyncio.to_thread(fetch_track_lyrics_detail, track_id)
    if not updated:
        raise HTTPException(status_code=404, detail="Pista no encontrada.")
    if isinstance(save_result, dict):
        updated["embedded_in_file"] = save_result.get("embedded_in_file")
        updated["embed_warning"] = str(save_result.get("embed_warning") or "")
    return updated


@app.get("/api/lyrics/database/overview", response_model=LyricsDatabaseOverviewResponse)
def get_lyrics_database_overview_endpoint(
    macro_theme_id: Optional[int] = Query(default=None),
    topics_limit: int = Query(default=120, ge=1, le=400),
) -> Dict[str, Any]:
    return {
        "summary": get_lyrics_library_summary(),
        "macro_themes": fetch_lyrics_macro_themes_stats(),
        "topics": fetch_lyric_topics(macro_theme_id=macro_theme_id, limit=topics_limit),
    }


@app.delete("/api/lyrics/database", response_model=LyricsLibrarySummary)
def clear_lyrics_database_endpoint(
    request: Request,
    target: str = Query(default="all", pattern="^(all|lyrics|tracks_llm|albums)$"),
) -> Dict[str, Any]:
    _require_destructive_confirmation(request)
    worker_active: List[str] = []
    for ch in ("lyrics_capture", "lyrics_llm", "album_lyrics_llm"):
        t = read_telemetry(ch, max_age_sec=3.5) or {}
        if t.get("is_running"):
            worker_active.append(ch)
    if worker_active:
        raise HTTPException(
            status_code=409,
            detail="No se puede borrar la base de datos de letras mientras el worker ejecuta: " + ", ".join(worker_active),
        )
    if target in ("all", "lyrics") and lyrics_orchestrator.get_status().get("is_running"):
        lyrics_orchestrator.stop()
    if target in ("all", "tracks_llm") and lyrics_llm_orchestrator.get_status().get("is_running"):
        lyrics_llm_orchestrator.stop()
    if target in ("all", "albums") and album_lyrics_llm_orchestrator.get_status().get("is_running"):
        album_lyrics_llm_orchestrator.stop()
    res = clear_lyrics_database(target=target)
    invalidate_lyrics_summary_cache()
    invalidate_rag_cache_for_db()
    return res


@app.get("/api/lyrics/database/search", response_model=LyricsDatabaseSearchResponse)
def search_lyrics_database_endpoint(
    q: str = Query(default=""),
    macro_theme_id: Optional[int] = Query(default=None),
    topic_id: Optional[int] = Query(default=None),
    macro_genre_id: Optional[int] = Query(default=None),
    language: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    min_valence: Optional[float] = Query(default=None),
    max_valence: Optional[float] = Query(default=None),
    min_rating: Optional[float] = Query(default=None, ge=0.0, le=5.0),
    max_rating: Optional[float] = Query(default=None, ge=0.0, le=5.0),
    min_plays: Optional[int] = Query(default=None, ge=0),
    max_plays: Optional[int] = Query(default=None, ge=0),
    min_added_date: Optional[str] = Query(default=None),
    max_added_date: Optional[str] = Query(default=None),
    sort_by: str = Query(default="plays"),
    sort_dir: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    return search_lyrics_database_tracks(
        query=q,
        macro_theme_id=macro_theme_id,
        topic_id=topic_id,
        macro_genre_id=macro_genre_id,
        language=language,
        status=status,
        min_valence=min_valence,
        max_valence=max_valence,
        min_rating=min_rating,
        max_rating=max_rating,
        min_plays=min_plays,
        max_plays=max_plays,
        min_added_date=min_added_date,
        max_added_date=max_added_date,
        sort_by=sort_by,
        sort_dir=sort_dir,
        limit=limit,
        offset=offset,
    )


def _resolve_or_create_chat_session(session_id: Optional[str], query_text: str) -> Dict[str, Any]:
    """Recupera una sesión existente o crea una nueva con título derivado de la consulta."""
    if session_id:
        existing = get_chat_session_detail(session_id)
        if existing:
            if int(existing.get("turn_count") or 0) == 0 and str(existing.get("title") or "") in (
                "",
                "Nueva conversación",
            ):
                updated = update_chat_session(session_id, title=query_text)
                if updated:
                    return updated
            return {k: v for k, v in existing.items() if k != "messages"}
    return create_chat_session(title=query_text)


from routers.chat_sessions_router import router as chat_sessions_router
app.include_router(chat_sessions_router)


@app.post("/api/lyrics/chat", response_model=LyricsChatResponse)
async def lyrics_rag_chat_endpoint(payload: LyricsChatRequest) -> Dict[str, Any]:
    if not payload.query or not payload.query.strip():
        raise HTTPException(status_code=400, detail="Escribe una pregunta para consultar al asistente lírico.")
    q_text = payload.query.strip()
    history_dicts = [{"role": m.role, "content": m.content} for m in payload.history]
    session_obj: Optional[Dict[str, Any]] = None
    if payload.persist_session:
        session_obj = await asyncio.to_thread(_resolve_or_create_chat_session, payload.session_id, q_text)
        await asyncio.to_thread(append_chat_message, session_obj["id"], "user", q_text)

    res = await asyncio.to_thread(
        query_lyrics_chatbot,
        q_text,
        history_dicts,
        payload.backend,
        payload.model_name,
        payload.top_k,
        payload.macro_theme_id,
        payload.active_galaxy_track_ids,
        topic_id=payload.topic_id,
    )
    if session_obj is not None:
        await asyncio.to_thread(
            append_chat_message,
            session_obj["id"],
            "assistant",
            str(res.get("answer") or ""),
            query_text=q_text,
            matched_tracks=res.get("matched_tracks") or [],
            matched_track_ids=res.get("matched_track_ids") or [],
            detected_filters=res.get("detected_filters") or {},
            retrieval_steps=res.get("retrieval_steps") or [],
            used_backend=str(res.get("used_backend") or ""),
            used_model=str(res.get("used_model") or ""),
            latency_ms=float(res.get("latency_ms") or 0.0),
            truncated=bool(res.get("truncated")),
        )
        res["session_id"] = session_obj["id"]
        res["session_title"] = session_obj["title"]
    return res


@app.post("/api/lyrics/chat/stream")
async def lyrics_rag_chat_stream_endpoint(payload: LyricsChatRequest, request: Request) -> StreamingResponse:
    if not payload.query or not payload.query.strip():
        raise HTTPException(status_code=400, detail="Escribe una pregunta para consultar al asistente lírico.")
    import json as _json

    q_text = payload.query.strip()
    history_dicts = [{"role": m.role, "content": m.content} for m in payload.history]
    session_obj: Optional[Dict[str, Any]] = None
    if payload.persist_session:
        session_obj = await asyncio.to_thread(_resolve_or_create_chat_session, payload.session_id, q_text)
        await asyncio.to_thread(append_chat_message, session_obj["id"], "user", q_text)

    async def _persisted_stream() -> Any:
        acc_answer = ""
        acc_reasoning = ""
        last_meta: Dict[str, Any] = {}
        final_done: Optional[Dict[str, Any]] = None
        persisted = False

        if session_obj is not None:
            evt_payload = _json.dumps(
                {"session_id": session_obj["id"], "title": session_obj["title"]},
                ensure_ascii=False,
            )
            yield f"event: session\ndata: {evt_payload}\n\n"

        def _parse_sse_block(raw_block: str) -> Tuple[str, Optional[Dict[str, Any]]]:
            ev_name = "message"
            d_lines: List[str] = []
            for ln in raw_block.splitlines():
                if ln.startswith("event:"):
                    ev_name = ln[6:].strip()
                elif ln.startswith("data:"):
                    d_lines.append(ln[5:].strip())
            if not d_lines:
                return ev_name, None
            try:
                parsed = _json.loads("\n".join(d_lines))
                return ev_name, parsed if isinstance(parsed, dict) else None
            except Exception:
                return ev_name, None

        async def _save_assistant_turn(is_partial: bool = False) -> None:
            nonlocal persisted
            if persisted or session_obj is None:
                return
            src = final_done if final_done is not None else last_meta
            answer_text = str(final_done.get("answer") if final_done is not None else acc_answer or "")
            if not answer_text.strip():
                return
            import anyio
            with anyio.CancelScope(shield=True):
                await asyncio.to_thread(
                    append_chat_message,
                    session_obj["id"],
                    "assistant",
                    answer_text,
                    query_text=q_text,
                    matched_tracks=src.get("matched_tracks") or [],
                    matched_track_ids=src.get("matched_track_ids") or [],
                    detected_filters=src.get("detected_filters") or {},
                    retrieval_steps=src.get("retrieval_steps") or [],
                    reasoning=acc_reasoning.strip(),
                    used_backend=str(src.get("used_backend") or ""),
                    used_model=str(src.get("used_model") or ""),
                    latency_ms=float(src.get("latency_ms") or 0.0),
                    truncated=bool(src.get("truncated")) or is_partial,
                )
            persisted = True

        sse_buf = ""
        try:
            async for chunk in stream_query_lyrics_chatbot(
                q_text,
                history_dicts,
                payload.backend,
                payload.model_name,
                payload.top_k,
                payload.macro_theme_id,
                payload.active_galaxy_track_ids,
                topic_id=payload.topic_id,
                is_disconnected=request.is_disconnected,
            ):
                if session_obj is not None:
                    text_chunk = chunk.decode("utf-8", errors="ignore") if isinstance(chunk, (bytes, bytearray)) else str(chunk)
                    sse_buf += text_chunk
                    while "\n\n" in sse_buf:
                        raw_blk, sse_buf = sse_buf.split("\n\n", 1)
                        ev_name, data = _parse_sse_block(raw_blk)
                        if data is None:
                            continue
                        if ev_name == "meta":
                            last_meta = data
                        elif ev_name == "reset_delta":
                            acc_answer = ""
                        elif ev_name == "delta":
                            acc_answer += str(data.get("content") or "")
                        elif ev_name == "reasoning_delta":
                            acc_reasoning += str(data.get("content") or "")
                        elif ev_name == "done":
                            final_done = data
                yield chunk
            if sse_buf.strip() and session_obj is not None:
                ev_name, data = _parse_sse_block(sse_buf)
                if ev_name == "done" and data is not None:
                    final_done = data
            await _save_assistant_turn(is_partial=(final_done is None))
        finally:
            if not persisted and acc_answer.strip() and session_obj is not None:
                try:
                    await _save_assistant_turn(is_partial=True)
                except Exception:
                    pass

    return StreamingResponse(
        _persisted_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/lyrics/chat/suggestions", response_model=LyricsInitialSuggestionsResponse)
async def lyrics_chat_suggestions_endpoint(
    count: int = Query(default=6, ge=2, le=12),
    macro_theme_id: Optional[int] = Query(default=None),
    topic_id: Optional[int] = Query(default=None),
) -> Dict[str, Any]:
    return await asyncio.to_thread(
        generate_initial_chat_suggestions,
        count,
        macro_theme_id,
        topic_id=topic_id,
    )


@app.post("/api/lyrics/chat/followups", response_model=LyricsChatFollowupResponse)
async def lyrics_chat_followups_endpoint(payload: LyricsChatFollowupRequest) -> Dict[str, Any]:
    if not payload.query or not payload.query.strip():
        raise HTTPException(status_code=400, detail="Falta la consulta original para generar preguntas de seguimiento.")
    matched_dicts = [m.model_dump() for m in payload.matched_tracks]
    return await asyncio.to_thread(
        generate_lyrics_followup_questions,
        payload.query.strip(),
        payload.answer,
        matched_dicts,
        payload.detected_filters,
        payload.retrieval_steps,
        payload.backend,
        payload.model_name,
        previous_questions=payload.previous_questions,
        previous_suggestions=payload.previous_suggestions,
    )


# ---------------------------------------------------------------------------
# Descubrimiento & Recomendaciones Híbridas (Last.fm + MERT/CLAP + Previews)
# ---------------------------------------------------------------------------


@app.get("/api/recommendations/graph/status", response_model=RecommendationGraphSyncStatusResponse)
def get_recommendations_graph_status() -> Dict[str, Any]:
    return lastfm_graph_sync_orchestrator.get_status()


@app.post("/api/recommendations/graph/sync/start", response_model=RecommendationGraphSyncStatusResponse)
def start_recommendations_graph_sync(req: RecommendationGraphSyncStartRequest) -> Dict[str, Any]:
    try:
        return lastfm_graph_sync_orchestrator.start_sync(
            seed_window=req.seed_window,
            max_seed_artists=req.max_seed_artists,
            max_seed_tracks=req.max_seed_tracks,
            include_station=req.include_station,
            force_refresh=req.force_refresh,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/recommendations/graph/sync/pause", response_model=RecommendationGraphSyncStatusResponse)
def pause_recommendations_graph_sync() -> Dict[str, Any]:
    return lastfm_graph_sync_orchestrator.pause_sync()


@app.post("/api/recommendations/graph/sync/resume", response_model=RecommendationGraphSyncStatusResponse)
def resume_recommendations_graph_sync() -> Dict[str, Any]:
    return lastfm_graph_sync_orchestrator.resume_sync()


@app.post("/api/recommendations/graph/sync/stop", response_model=RecommendationGraphSyncStatusResponse)
def stop_recommendations_graph_sync() -> Dict[str, Any]:
    return lastfm_graph_sync_orchestrator.stop_sync()


@app.get("/api/recommendations", response_model=RecommendationListResponse)
async def get_recommendations_endpoint(
    scope: Literal["local", "external"] = Query(default="local"),
    category: str = Query(default="all"),
    seed_window: str = Query(default="180d"),
    social_weight: float = Query(default=0.60, ge=0.0, le=1.0),
    max_plays: int = Query(default=0, ge=0, le=50),
    require_unheard_plex: bool = Query(default=False),
    forgotten_days: int = Query(default=365, ge=30, le=3650),
    search: str = Query(default=""),
    limit: int = Query(default=72, ge=1, le=200),
) -> Dict[str, Any]:
    return await asyncio.to_thread(
        compute_recommendations,
        scope,
        category,
        seed_window,
        social_weight,
        max_plays,
        require_unheard_plex,
        forgotten_days,
        search,
        limit,
    )


@app.get("/api/recommendations/entity-detail", response_model=RecommendationEntityDetailResponse)
async def get_recommendation_entity_detail_endpoint(
    scope: Literal["local", "external"] = Query(default="local"),
    entity_type: Literal["artist", "album", "track"] = Query(default="album"),
    artist: str = Query(...),
    title: str = Query(default=""),
    album: str = Query(default=""),
    track_id: Optional[int] = Query(default=None),
) -> Dict[str, Any]:
    return await get_recommendation_entity_detail(
        scope=scope,
        entity_type=entity_type,
        artist=artist,
        title=title,
        album=album,
        track_id=track_id,
    )


@app.post("/api/recommendations/preview", response_model=ExternalPreviewResolveResponse)
async def resolve_external_preview_endpoint(payload: ExternalPreviewResolveRequest) -> Dict[str, Any]:
    if not payload.artist or not payload.artist.strip():
        raise HTTPException(status_code=400, detail="Falta el nombre del artista para resolver la preview.")
    return await preview_resolver_service.resolve_preview(
        entity_type=payload.entity_type,
        artist=payload.artist.strip(),
        title=payload.title.strip(),
        album=payload.album.strip(),
        force_refresh=payload.force_refresh,
    )


@app.post("/api/recommendations/feedback")
async def save_recommendation_feedback_endpoint(payload: RecommendationFeedbackRequest) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(
            set_recommendation_feedback,
            payload.entity_type,
            payload.status,
            payload.artist,
            payload.title,
            payload.album,
            payload.entity_key,
            payload.cover_url,
            payload.local_track_id,
            payload.notes,
            payload.reason_summary,
            payload.snooze_days,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/recommendations/wishlist", response_model=RecommendationWishlistResponse)
async def get_recommendations_wishlist_endpoint(
    include_acquired: bool = Query(default=True),
    include_dismissed: bool = Query(default=False),
) -> Dict[str, Any]:
    return await asyncio.to_thread(list_wishlist_items, include_acquired, include_dismissed)


@app.post("/api/recommendations/wishlist/reconcile", response_model=RecommendationWishlistResponse)
async def reconcile_recommendations_wishlist_endpoint() -> Dict[str, Any]:
    def _run_reconcile() -> Dict[str, Any]:
        invalidate_recommendations_caches(include_acoustic=False)
        reconcile_wishlist_with_library()
        return list_wishlist_items(include_acquired=True, include_dismissed=False)

    return await asyncio.to_thread(_run_reconcile)


@app.post("/api/recommendations/export-m3u")
async def export_recommendations_m3u_endpoint(payload: RecommendationM3uExportRequest) -> Response:
    if not payload.track_ids:
        raise HTTPException(status_code=400, detail="No hay pistas locales seleccionadas para exportar.")
    content = await asyncio.to_thread(build_recommendations_m3u8, payload.track_ids)
    safe_name = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in (payload.playlist_name or "recomendaciones"))
    return Response(
        content=content.encode("utf-8"),
        media_type="audio/x-mpegurl; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}.m3u8"',
        },
    )


@app.get("/api/recommendations/new-releases", response_model=NewReleasesListResponse)
async def get_new_releases_endpoint(
    release_tab: Literal["out_now", "coming_soon"] = Query(default="out_now"),
    source_filter: Literal["all", "scrobbled", "similar"] = Query(default="all"),
    record_types: Literal["all", "albums_eps", "albums", "singles"] = Query(default="all"),
    recency_days: int = Query(default=120, ge=14, le=730),
    sort_by: Literal["release_date", "affinity"] = Query(default="release_date"),
    seed_window: str = Query(default="180d"),
    hide_in_library: bool = Query(default=False),
    search: str = Query(default=""),
    limit: int = Query(default=84, ge=1, le=200),
) -> Dict[str, Any]:
    return await asyncio.to_thread(
        compute_new_releases,
        release_tab,
        source_filter,
        record_types,
        recency_days,
        sort_by,
        seed_window,
        hide_in_library,
        search,
        limit,
    )


@app.get("/api/recommendations/new-releases/sync/status", response_model=NewReleasesSyncStatusResponse)
def get_new_releases_sync_status() -> Dict[str, Any]:
    return new_releases_sync_orchestrator.get_status()


@app.post("/api/recommendations/new-releases/sync/start", response_model=NewReleasesSyncStatusResponse)
def start_new_releases_sync(req: NewReleasesSyncStartRequest) -> Dict[str, Any]:
    return new_releases_sync_orchestrator.start_sync(
        seed_window=req.seed_window,
        max_artists=req.max_artists,
        force_refresh=req.force_refresh,
    )


@app.post("/api/recommendations/new-releases/sync/stop", response_model=NewReleasesSyncStatusResponse)
def stop_new_releases_sync() -> Dict[str, Any]:
    return new_releases_sync_orchestrator.stop_sync()


# ---------------------------------------------------------------------------
# Taxonomía Jerárquica de Géneros (2 niveles vía LM Studio) y Asesor Bajo Demanda
# ---------------------------------------------------------------------------


@app.get("/api/taxonomy/genres/summary", response_model=GenreTaxonomySummaryResponse)
def get_genre_taxonomy_summary_endpoint() -> Dict[str, Any]:
    return get_genre_taxonomy_summary()


@app.get("/api/taxonomy/genres/status", response_model=GenreTaxonomyStatusResponse)
def get_genre_taxonomy_status_endpoint(probe_llm: bool = Query(default=False)) -> Dict[str, Any]:
    return genre_taxonomy_orchestrator.get_status(include_summary=True, probe_llm=probe_llm)


@app.post("/api/taxonomy/genres/start", response_model=GenreTaxonomyStatusResponse)
def start_genre_taxonomy_endpoint(req: GenreTaxonomyStartRequest) -> Dict[str, Any]:
    try:
        return genre_taxonomy_orchestrator.start(
            force=req.force,
            max_albums=req.max_albums,
            model=req.model,
            base_url=req.base_url,
            concurrency=req.concurrency,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/api/taxonomy/genres/pause", response_model=GenreTaxonomyStatusResponse)
def pause_genre_taxonomy_endpoint() -> Dict[str, Any]:
    return genre_taxonomy_orchestrator.pause()


@app.post("/api/taxonomy/genres/resume", response_model=GenreTaxonomyStatusResponse)
def resume_genre_taxonomy_endpoint() -> Dict[str, Any]:
    return genre_taxonomy_orchestrator.resume()


@app.post("/api/taxonomy/genres/stop", response_model=GenreTaxonomyStatusResponse)
def stop_genre_taxonomy_endpoint() -> Dict[str, Any]:
    return genre_taxonomy_orchestrator.stop()


@app.delete("/api/taxonomy/genres", response_model=GenreTaxonomySummaryResponse)
def clear_genre_taxonomy_endpoint() -> Dict[str, Any]:
    return clear_genre_taxonomy()


@app.post("/api/recommendations/advisor/explain", response_model=DiscoverAdvisorExplainResponse)
async def advisor_explain_recommendation_endpoint(
    payload: DiscoverAdvisorExplainRequest,
) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(explain_recommendation_item, payload.model_dump())
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/api/recommendations/advisor/briefing", response_model=DiscoverAdvisorBriefingResponse)
async def advisor_briefing_endpoint(
    payload: DiscoverAdvisorBriefingRequest,
) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(generate_rediscovery_briefing, payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


# ---------------------------------------------------------------------------
# Pestaña Experimentos: Puente Sonoro (Transición A -> B)
# ---------------------------------------------------------------------------


@app.get("/api/experiments/tracks/search", response_model=List[ExperimentTrackPickerItem])
async def search_experiments_tracks_endpoint(
    q: str = Query(default="", description="Búsqueda multi-token por título, artista, álbum, género o Camelot"),
    limit: int = Query(default=25, ge=1, le=100),
    random_pair: bool = Query(default=False),
) -> List[Dict[str, Any]]:
    return await asyncio.to_thread(
        search_experiment_tracks,
        q,
        limit,
        random_pair,
    )


@app.post("/api/experiments/transition", response_model=TrackTransitionResponse)
async def compute_experiment_transition_endpoint(
    payload: TrackTransitionRequest,
) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(
            compute_track_transition,
            payload.start_track_id,
            payload.end_track_id,
            payload.steps,
            payload.mode,
            payload.avoid_same_artist,
            payload.excluded_track_ids,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get(
    "/api/experiments/tracks/{track_id}/most-dissimilar",
    response_model=ExperimentDissimilarTrackResponse,
)
async def get_most_dissimilar_experiment_track_endpoint(
    track_id: int,
    mode: Literal["hybrid", "neural", "dj_flow", "lyrical_mood"] = Query(default="hybrid"),
    avoid_same_artist: bool = Query(default=True),
    exclude_ids: str = Query(default=""),
) -> Dict[str, Any]:
    parsed_excludes: List[int] = []
    if exclude_ids.strip():
        for raw_part in exclude_ids.split(","):
            raw_part = raw_part.strip()
            if raw_part.isdigit():
                parsed_excludes.append(int(raw_part))
    try:
        return await asyncio.to_thread(
            find_most_dissimilar_track,
            track_id,
            mode,
            avoid_same_artist,
            parsed_excludes,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


from routers.experiments_router import router as experiments_router
app.include_router(experiments_router)

from routers.export_router import router as export_router
app.include_router(export_router)


# ---------------------------------------------------------------------------
# Montaje del Frontend Compilado (Servidor Web Único / Acceso LAN y Local)
# ---------------------------------------------------------------------------
from pathlib import Path
from fastapi.staticfiles import StaticFiles

FRONTEND_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if FRONTEND_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import os
    import uvicorn

    reload_mode = os.getenv("SONIC_ANIMA_RELOAD", "false").lower() in ("1", "true", "yes")

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=reload_mode,
        reload_excludes=["*.npy", "*.tmp.npy", "*.db*", ".projection_cache/*", ".model_cache/*"] if reload_mode else None,
    )
