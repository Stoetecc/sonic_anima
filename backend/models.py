"""Esquemas Pydantic de datos para el motor de análisis, proyecciones 2D/3D y TODO list."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

PresetType = Literal["FAST", "DEEP"]
ReanalysisPolicy = Literal["UNANALYZED_ONLY", "UPGRADE_QUALITY"]
AlgorithmType = Literal["tsne", "umap", "pca", "manual"]
ScalingType = Literal["linear", "robust", "logarithmic"]
FeatureSpaceType = Literal["hybrid", "mert_only", "clap_only", "deep_only", "dsp_only", "ultra_hybrid"]
ClusteringSpaceType = Literal["spatial_3d", "latent_nd"]
ClusteringMethodType = Literal["hdbscan", "kmeans"]


class StatisticalSummary(BaseModel):
    """Agregación estadística por ventanas temporales de una métrica acústica."""

    mean: float
    std: float
    median: float
    p10: float
    p90: float


class TrackSummaryNode(BaseModel):
    """Nodo ligero optimizado para transferir hasta 30.000 puntos al canvas WebGL."""

    id: int
    file_path: str
    title: str
    artist: str
    album: str
    genre: str
    year: Optional[int] = None
    format: str
    bitrate_kbps: Optional[int] = None
    sample_rate: Optional[int] = None
    preset_analyzed: str
    preset_level: int
    partial_hash: Optional[str] = ""
    camelot_code: Optional[str] = ""
    musical_key: Optional[str] = ""
    is_live: Optional[int] = 0
    is_instrumental: Optional[int] = 0
    user_play_count: Optional[int] = 0
    last_played_at: Optional[str] = None
    file_added_at: Optional[str] = None
    user_rating: Optional[float] = 0.0
    lyrics_status: Optional[str] = "pending"
    lyric_macro_theme_id: Optional[int] = 0
    macro_genre_id: Optional[int] = 0
    macro_genre: str = ""
    clean_subgenres: List[str] = Field(default_factory=list)
    x: float
    y: float
    z: float
    metrics: Dict[str, float]


class ClusteredTopicRef(BaseModel):
    id: int
    name: str
    macro_theme_id: Optional[int] = None
    confidence: float = 1.0


class TrackAlbumProfileRef(BaseModel):
    album_id: int
    album_name: str
    artist_name: str
    year: Optional[int] = None
    macro_theme_id: Optional[int] = None
    macro_theme_name: Optional[str] = None
    macro_theme_color: Optional[str] = None
    secondary_macro_theme_id: Optional[int] = None
    secondary_macro_theme_name: Optional[str] = None
    sub_topics: List[str] = Field(default_factory=list)
    concept_summary: str = ""
    narrative_arc: str = ""
    emotional_progression: str = ""
    recurring_motifs: List[str] = Field(default_factory=list)
    dominant_tone: str = ""
    album_valence: Optional[float] = None
    cohesion_score: Optional[float] = None
    track_count: int = 0
    track_order: int = 0
    role_in_album: str = ""


class TrackLyricsDetailResponse(BaseModel):
    """Letra completa, .LRC sincronizado y análisis temático/semántico por IA de una pista."""

    track_id: int
    genre: str = ""
    macro_genre_id: int = 0
    macro_genre: str = ""
    clean_subgenres: List[str] = Field(default_factory=list)
    lyrics_status: str = "pending"
    source: str = ""
    language: str = ""
    is_synced: bool = False
    plain_lyrics: str = ""
    synced_lrc: str = ""
    lyric_line_count: int = 0
    fetched_at: Optional[str] = None
    llm_status: str = "pending"
    llm_model: str = ""
    macro_theme_id: Optional[int] = None
    macro_theme_name: Optional[str] = None
    macro_theme_slug: Optional[str] = None
    macro_theme_color: Optional[str] = None
    sub_topics: List[str] = Field(default_factory=list)
    clustered_topics: List[ClusteredTopicRef] = Field(default_factory=list)
    summary: str = ""
    emotional_tone: str = ""
    lyric_valence: Optional[float] = None
    poetic_density: Optional[float] = None
    key_quote: str = ""
    llm_analyzed_at: Optional[str] = None
    error_message: str = ""
    album_profile: Optional[TrackAlbumProfileRef] = None
    embedded_in_file: Optional[bool] = None
    embed_warning: str = ""


class TrackDetailResponse(BaseModel):
    """Inspección completa de una canción seleccionada en el mapa 2D/3D."""

    id: int
    file_path: str
    title: str
    artist: str
    album: str
    genre: str
    macro_genre_id: int = 0
    macro_genre: str = ""
    clean_subgenres: List[str] = Field(default_factory=list)
    year: Optional[int] = None
    format: str
    bitrate_kbps: Optional[int] = None
    sample_rate: Optional[int] = None
    bit_depth: Optional[int] = None
    channels: Optional[int] = None
    status: str
    preset_analyzed: str
    preset_level: int
    partial_hash: Optional[str] = ""
    camelot_code: Optional[str] = ""
    musical_key: Optional[str] = ""
    is_live: Optional[int] = 0
    is_instrumental: Optional[int] = 0
    user_play_count: Optional[int] = 0
    last_played_at: Optional[str] = None
    file_added_at: Optional[str] = None
    user_rating: Optional[float] = 0.0
    plex_view_count: Optional[int] = 0
    plex_last_viewed_at: Optional[str] = None
    analyzed_at: Optional[str] = None
    scalar_metrics: Dict[str, float]
    statistical_metrics: Dict[str, StatisticalSummary]
    external_metadata: Dict[str, Any] = Field(default_factory=dict)
    mert_embedding: Optional[List[float]] = None
    lyrics_data: Optional[TrackLyricsDetailResponse] = None
    recent_scrobbles: List[Dict[str, Any]] = Field(default_factory=list)


class AudioWaveformResponse(BaseModel):
    """Envolvente de picos normalizados y disponibilidad del archivo físico para el mini-reproductor."""

    track_id: int
    available: bool
    reason: Optional[str] = None
    duration_sec: float = 0.0
    format: str = ""
    points: int = 96
    peaks: List[float] = Field(default_factory=list)


class AcousticNeighborTrack(BaseModel):
    """Información resumida de una pista vecina sónica para cálculo de SAA."""

    id: int
    title: str
    artist: str
    album: str
    genre: str
    format: str
    distance: float
    similarity_pct: float
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


class TrackSimilarityResponse(BaseModel):
    """Respuesta con las 5 pistas más cercanas y 5 más lejanas en SAA y distancias relativas."""

    track_id: int
    total_tracks: int
    feature_space: str
    scaling: str
    closest: List[AcousticNeighborTrack] = Field(default_factory=list)
    furthest: List[AcousticNeighborTrack] = Field(default_factory=list)
    distances: List[float] = Field(default_factory=list)


class StartAnalysisRequest(BaseModel):
    """Petición para iniciar o reanudar el análisis acústico de una carpeta."""

    folder_path: str
    preset: PresetType = "DEEP"
    policy: ReanalysisPolicy = "UPGRADE_QUALITY"
    max_workers: Optional[int] = None
    max_tracks: Optional[int] = Field(
        default=None,
        description="Cantidad fija o límite máximo de canciones a procesar (None o <= 0 = sin límite)",
    )
    auto_precompute: bool = Field(
        default=True,
        description="Calcular automáticamente el mapa UMAP 3D y constelaciones al finalizar el análisis",
    )


class SetAutoPrecomputeRequest(BaseModel):
    """Petición para activar o desactivar el auto-cálculo de proyecciones."""

    auto_precompute: bool


class AnalysisProgressResponse(BaseModel):
    """Estado en tiempo real del orquestador de análisis y checkpointing."""

    state: Literal["IDLE", "SCANNING", "RUNNING", "PAUSED", "STOPPING", "COMPLETED", "ERROR"]
    auto_precompute: bool = True
    folder_path: Optional[str] = None
    last_folder_path: Optional[str] = None
    recent_folders: List[str] = Field(default_factory=list)
    active_preset: Optional[PresetType] = None
    policy: Optional[ReanalysisPolicy] = None
    max_tracks: Optional[int] = None
    total_discovered: int = 0
    queued_for_job: int = 0
    processed_in_job: int = 0
    skipped_in_job: int = 0
    failed_in_job: int = 0
    current_file: Optional[str] = None
    tracks_per_sec: float = 0.0
    gpu_available: bool = False
    gpu_device_name: Optional[str] = None
    neural_model_name: Optional[str] = None
    neural_model_ready: bool = False
    library_counts: Dict[str, int] = Field(default_factory=dict)
    recent_tracks: List[Dict[str, Any]] = Field(default_factory=list)
    last_error: Optional[str] = None


class ProjectionRequest(BaseModel):
    """Parámetros de proyección dimensional y escalado matemático."""

    algorithm: AlgorithmType = "umap"
    dimensions: Literal[2, 3] = 3
    scaling: ScalingType = "robust"
    feature_space: FeatureSpaceType = "ultra_hybrid"
    axis_x: str = "bpm"
    axis_y: str = "spectral_centroid_mean"
    axis_z: str = "lufs_integrated_approx"
    perplexity: float = 30.0
    n_neighbors: int = 25
    min_dist: float = 0.1
    use_demo_if_empty: bool = True
    demo_count: int = 30000
    coords_only: bool = False
    cached_count: Optional[int] = None
    cached_is_demo: Optional[bool] = None
    force_refresh: bool = False
    allow_compute: bool = False


class ProjectionResponse(BaseModel):
    """Respuesta con los puntos proyectados y las métricas disponibles."""

    is_demo_data: bool
    total_points: int
    algorithm: AlgorithmType
    dimensions: int
    scaling: ScalingType
    feature_space: FeatureSpaceType = "ultra_hybrid"
    deep_tracks_count: int = 0
    embedding_dim: int = 0
    available_metrics: List[str]
    nodes: List[TrackSummaryNode] = Field(default_factory=list)
    coords: Optional[List[List[float]]] = None
    not_precomputed: bool = False


class PrecomputeStatusResponse(BaseModel):
    """Estado en tiempo real del motor de preprocesamiento por lotes de proyecciones."""

    is_active: bool
    status: Literal["IDLE", "RUNNING", "COMPLETED", "CANCELLED", "ERROR"]
    total_combinations: int = 1
    completed_combinations: int = 0
    current_index: int = 0
    current_combination: Optional[Dict[str, str]] = None
    elapsed_seconds: float = 0.0
    eta_seconds: Optional[float] = None
    cached_count: int = 0
    total_count: int = 1
    matrix: Dict[str, Dict[str, Dict[str, bool]]] = Field(default_factory=dict)
    constellation_matrix: Dict[str, Dict[str, Dict[str, bool]]] = Field(default_factory=dict)
    constellations_cached_count: int = 0
    error_message: Optional[str] = None
    last_finished_at: Optional[str] = None


class StartPrecomputeRequest(BaseModel):
    """Parámetros de selección para el pre-cálculo masivo en segundo plano."""

    algorithms: Optional[List[AlgorithmType]] = None
    scalings: Optional[List[ScalingType]] = None
    feature_spaces: Optional[List[FeatureSpaceType]] = None
    force_refresh: bool = False
    include_constellations: bool = True
    full_constellation_sweep: bool = False


class ConstellationSweepRequest(BaseModel):
    """Parámetros para solicitar un barrido masivo de granularidad de constelaciones."""

    algorithm: AlgorithmType = "umap"
    dimensions: Literal[2, 3] = 3
    scaling: ScalingType = "robust"
    feature_space: FeatureSpaceType = "ultra_hybrid"
    axis_x: str = "bpm"
    axis_y: str = "spectral_centroid_mean"
    axis_z: str = "lufs_integrated_approx"
    spaces: Optional[List[ClusteringSpaceType]] = None
    methods: Optional[List[ClusteringMethodType]] = None
    force_refresh: bool = False


class ConstellationSweepStatusResponse(BaseModel):
    """Estado y métricas del barrido de granularidad de constelaciones."""

    is_active: bool
    status: Literal["IDLE", "RUNNING", "COMPLETED", "CANCELLED", "ERROR"]
    total_steps: int = 0
    completed_steps: int = 0
    current_step_label: Optional[str] = None
    elapsed_seconds: float = 0.0
    eta_seconds: Optional[float] = None
    error_message: Optional[str] = None
    stats: Dict[str, Any] = Field(default_factory=dict)


class ConstellationRequest(BaseModel):
    """Parámetros para la detección no supervisada de constelaciones sonoras (ROADMAP-002)."""

    algorithm: AlgorithmType = "umap"
    dimensions: Literal[2, 3] = 3
    scaling: ScalingType = "robust"
    feature_space: FeatureSpaceType = "ultra_hybrid"
    axis_x: str = "bpm"
    axis_y: str = "spectral_centroid_mean"
    axis_z: str = "lufs_integrated_approx"
    perplexity: float = 30.0
    n_neighbors: int = 25
    min_dist: float = 0.1
    use_demo_if_empty: bool = True
    demo_count: int = 30000
    clustering_space: ClusteringSpaceType = "spatial_3d"
    clustering_method: ClusteringMethodType = "hdbscan"
    min_cluster_size: int = Field(default=35, ge=10, le=2000)
    n_clusters: int = Field(default=24, ge=2, le=250)
    assign_noise: bool = False
    core_percentile: float = Field(default=85.0, ge=50.0, le=100.0)
    force_refresh: bool = False
    allow_compute: bool = True


class ConstellationClusterSummary(BaseModel):
    """Resumen geométrico, acústico y semántico de una constelación sonora detectada."""

    cluster_id: int
    name: str
    short_label: str
    color: str
    track_count: int
    pct_of_library: float
    centroid: List[float]
    bounding_radius: float = 12.0
    clap_descriptor: str = ""
    clap_score: float = 0.0
    dominant_genre: str = ""
    top_genres: List[Dict[str, Any]] = Field(default_factory=list)
    top_artists: List[Dict[str, Any]] = Field(default_factory=list)
    metrics_summary: Dict[str, float] = Field(default_factory=dict)
    hull_positions: List[float] = Field(default_factory=list)
    hull_edges: List[float] = Field(default_factory=list)
    mst_segments: List[float] = Field(default_factory=list)


class ConstellationResponse(BaseModel):
    """Respuesta completa del motor de detección de constelaciones sonoras."""

    is_demo_data: bool
    total_tracks: int
    clustered_tracks: int
    noise_tracks: int
    clustering_space: ClusteringSpaceType
    clustering_method: ClusteringMethodType
    clap_zero_shot_active: bool = False
    clusters: List[ConstellationClusterSummary] = Field(default_factory=list)
    node_cluster_ids: List[int] = Field(default_factory=list)
    not_precomputed: bool = False


EnrichmentMode = Literal["UNENRICHED_ONLY", "MISSING_GENRE_ONLY", "ALL_TRACKS"]


class EnrichmentStartRequest(BaseModel):
    """Parámetros para iniciar el proceso de enriquecimiento online por lotes."""

    mode: EnrichmentMode = "UNENRICHED_ONLY"
    max_tracks: Optional[int] = None
    override_genre: bool = False
    override_year: bool = False


class EnrichmentProgressResponse(BaseModel):
    """Estado y métricas de rendimiento en tiempo real del orquestador de enriquecimiento."""

    state: str
    mode: str
    total_candidates: int
    processed_tracks: int
    enriched_tracks: int
    failed_tracks: int
    cached_albums_hit: int
    api_calls_musicbrainz: int
    api_calls_lastfm: int
    current_artist: Optional[str] = None
    current_album: Optional[str] = None
    current_track: Optional[str] = None
    tracks_per_sec: float = 0.0
    last_error: Optional[str] = None
    has_lastfm_key: bool = False
    library_summary: Dict[str, Any] = Field(default_factory=dict)


class LastFmConfigUpdateRequest(BaseModel):
    """Configuración de la API Key y nombre de usuario de Last.fm."""

    api_key: Optional[str] = None
    username: Optional[str] = None


LastFmSyncMode = Literal["INCREMENTAL", "RECENT", "FULL"]


class LastFmSyncStartRequest(BaseModel):
    """Parámetros para iniciar la sincronización de scrobbles de Last.fm."""

    mode: LastFmSyncMode = "INCREMENTAL"
    relink_existing: bool = True
    months: Optional[int] = Field(default=None, ge=1, le=120)


class LastFmSyncStatusResponse(BaseModel):
    """Estado en vivo de la sincronización del historial de Last.fm."""

    state: str
    mode: str = "INCREMENTAL"
    window_months: Optional[int] = None
    phase: str = "idle"
    current_page: int = 0
    total_pages: int = 0
    scrobbles_fetched: int = 0
    scrobbles_inserted: int = 0
    scrobbles_matched: int = 0
    scrobbles_removed: int = 0
    items_per_sec: float = 0.0
    elapsed_seconds: float = 0.0
    eta_seconds: Optional[float] = None
    last_error: Optional[str] = None
    has_api_key: bool = False
    username: str = ""
    traza_enabled: bool = False
    traza_url: str = ""
    summary: Dict[str, Any] = Field(default_factory=dict)


class TrazaConfigUpdateRequest(BaseModel):
    """Configuración de conexión con Traza (/api/v1/music/*)."""

    url: Optional[str] = None
    token: Optional[str] = None


class TrazaTestRequest(BaseModel):
    """Parámetros opcionales para probar la conexión con Traza antes de guardar."""

    url: Optional[str] = None
    token: Optional[str] = None


PlexSourceMode = Literal["api", "sqlite"]


class PlexConfigUpdateRequest(BaseModel):
    """Configuración del origen de puntuaciones por estrellas de Plex Media Server."""

    source_mode: Optional[PlexSourceMode] = None
    server_url: Optional[str] = None
    token: Optional[str] = None
    db_path: Optional[str] = None


class PlexTestRequest(BaseModel):
    """Parámetros opcionales para probar la conexión con Plex antes de guardar."""

    source_mode: Optional[PlexSourceMode] = None
    server_url: Optional[str] = None
    token: Optional[str] = None
    db_path: Optional[str] = None


class PlexSyncStartRequest(BaseModel):
    """Parámetros para iniciar la importación de valoraciones por estrellas de Plex."""

    source_mode: Optional[PlexSourceMode] = None


class PlexSyncStatusResponse(BaseModel):
    """Estado en tiempo real de la sincronización de estrellas de Plex."""

    state: str
    source_mode: str = "api"
    phase: str = "idle"
    tracks_scanned: int = 0
    rated_tracks_found: int = 0
    tracks_matched: int = 0
    matched_by_path: int = 0
    matched_by_metadata: int = 0
    elapsed_seconds: float = 0.0
    last_error: Optional[str] = None
    is_configured: bool = False
    server_url: str = "http://127.0.0.1:32400"
    has_token: bool = False
    db_path: str = ""
    summary: Dict[str, Any] = Field(default_factory=dict)


class TrackRatingUpdateRequest(BaseModel):
    """Petición para establecer o limpiar la valoración por estrellas (0.0..5.0★) de una pista."""

    user_rating: float = Field(..., ge=0.0, le=5.0)


class TrackRatingUpdateResponse(BaseModel):
    """Respuesta tras guardar y sincronizar la valoración por estrellas con Plex."""

    track_id: int
    user_rating: float
    plex_synced: bool = False
    traza_synced: bool = False
    plex_rating_key: Optional[str] = None
    message: str = ""


# =============================================================================
# PIPELINE UNIFICADO (CENTRO DE PROCESAMIENTO Y DIAGRAMA DE FLUJO)
# =============================================================================


class PipelineStartRequest(BaseModel):
    """Parámetros para iniciar el pipeline de procesamiento integral."""

    folder_path: str
    preset: PresetType = "DEEP"
    include_enrichment: bool = True
    include_lastfm_sync: bool = True
    include_plex_sync: bool = True
    include_projections_and_constellations: bool = True
    full_constellation_sweep: bool = False
    include_lyrics_rag: bool = False
    include_lyrics_llm: bool = True
    policy: ReanalysisPolicy = "UPGRADE_QUALITY"
    max_tracks: Optional[int] = None


class PipelineStatusResponse(BaseModel):
    """Estado unificado del pipeline para el diagrama de flujo y telemetría."""

    state: str
    folder_path: Optional[str] = None
    preset: str = "DEEP"
    include_enrichment: bool = True
    include_lastfm_sync: bool = True
    include_plex_sync: bool = True
    include_projections_and_constellations: bool = True
    full_constellation_sweep: bool = False
    include_lyrics_rag: bool = False
    include_lyrics_llm: bool = True
    current_phase_index: int = 0
    current_phase_id: str = "idle"
    overall_progress_pct: float = 0.0
    elapsed_seconds: float = 0.0
    eta_seconds: Optional[float] = None
    speed_label: str = "--"
    last_error: Optional[str] = None
    phases: Dict[str, Any] = Field(default_factory=dict)
    current_item: Optional[Dict[str, Any]] = None
    recent_tracks: List[Dict[str, Any]] = Field(default_factory=list)
    library_counts: Dict[str, Any] = Field(default_factory=dict)
    lyrics_summary: Dict[str, Any] = Field(default_factory=dict)
    has_lastfm_key: bool = False
    lastfm_username: str = ""
    is_plex_configured: bool = False
    plex_source_mode: str = "api"


class PipelineEstimatePhase(BaseModel):
    """Estimación individual de una fase del pipeline."""

    id: str
    label: str
    enabled: bool
    items: int = 0
    unit: Optional[str] = None
    rate: Optional[float] = None
    seconds: float = 0.0
    source: str = "default"
    samples: int = 0
    skipped_reason: Optional[str] = None
    note: Optional[str] = None


class PipelineEstimateResponse(BaseModel):
    """Estimación predictiva completa del pipeline basada en métricas reales."""

    folder_path: str = ""
    preset: str = "DEEP"
    policy: str = "UPGRADE_QUALITY"
    phases: List[PipelineEstimatePhase] = Field(default_factory=list)
    total_seconds: float = 0.0
    range_low_seconds: float = 0.0
    range_high_seconds: float = 0.0
    confidence: str = "initial"
    nothing_to_do: bool = False
    audio_by_preset: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    note: str = ""


# =============================================================================
# LABORATORIO ACÚSTICO / AUDIO-LLM (TASK-022: QWEN2-AUDIO & MOSS-MUSIC)
# =============================================================================

AudioLabModelType = Literal[
    "qwen2_audio",
    "moss_music_instruct",
    "moss_music_thinking",
    "hybrid_dsp",
]

AudioLabPresetType = Literal[
    "genre_breakdown",
    "instrumentation",
    "production_critique",
    "vocal_analysis",
    "json_tags",
    "custom",
]


class AudioLabModelOption(BaseModel):
    id: str
    name: str
    description: str
    vram_estimate_gb: float
    specialty: str
    is_experimental: bool = False


class AudioLabStatusResponse(BaseModel):
    status: Literal["not_loaded", "loading", "loaded", "error"]
    current_model: str
    device: str
    device_name: str
    is_cuda_available: bool
    vram_allocated_mb: float
    vram_reserved_mb: float
    vram_total_mb: float
    vram_free_mb: float
    status_message: str
    available_models: List[AudioLabModelOption] = Field(default_factory=list)


class AudioLabLoadRequest(BaseModel):
    model_id: str = "qwen2_audio"
    precision: Literal["float16", "bfloat16", "4bit"] = "float16"


class AudioLabQueryRequest(BaseModel):
    track_id: int
    model_id: str = "qwen2_audio"
    preset: AudioLabPresetType = "genre_breakdown"
    custom_prompt: Optional[str] = None
    start_sec: float = 0.0
    duration_sec: float = 30.0
    max_new_tokens: int = 512
    temperature: float = 0.2
    allow_simulation: bool = False


class AudioLabQueryResponse(BaseModel):
    track_id: int
    track_title: str
    track_artist: str
    model_used: str
    preset_used: str
    prompt_sent: str
    analysis_text: str
    parsed_json: Optional[Dict[str, Any]] = None
    execution_time_sec: float
    audio_slice_info: Dict[str, Any] = Field(default_factory=dict)
    metrics_context: Optional[Dict[str, Any]] = None
    is_simulation: bool = False


class AudioLabSaveTagsRequest(BaseModel):
    track_id: int
    tags: List[str]
    primary_genre: Optional[str] = None
    subgenres: Optional[List[str]] = None
    critique_summary: Optional[str] = None
    full_response: Optional[str] = None
    model_id: str = "qwen2_audio"


class TrackSearchResultItem(BaseModel):
    id: int
    title: str
    artist: str
    album: str
    genre: str
    format: str
    duration_sec: float = 0.0
    has_tags: bool = False


# ---------------------------------------------------------------------------
# Modelos de Letras, Base de Datos Temática, LLM Local y Chatbot RAG
# ---------------------------------------------------------------------------


class LyricsLibrarySummary(BaseModel):
    total_completed_tracks: int = 0
    instrumental_tracks: int = 0
    lyrics_found: int = 0
    lyrics_synced: int = 0
    lyrics_not_found: int = 0
    lyrics_pending: int = 0
    lyrics_error: int = 0
    llm_analyzed: int = 0
    llm_pending: int = 0
    llm_error: int = 0
    total_topics: int = 0
    macro_themes_populated: int = 0
    albums_analyzed: int = 0
    albums_eligible: int = 0
    fts5_available: bool = True
    source_counts: Dict[str, int] = Field(default_factory=dict)
    language_counts: Dict[str, int] = Field(default_factory=dict)


class AlbumLyricsLLMStartRequest(BaseModel):
    limit: int = Field(default=200, ge=1, le=10000)
    backend: str = "ollama"  # "auto" | "ollama" | "heuristic"
    model_name: Optional[str] = None
    force: bool = False
    artist: Optional[str] = None
    album: Optional[str] = None


class AlbumLyricsLLMStatusResponse(BaseModel):
    is_running: bool = False
    is_paused: bool = False
    phase: str = "idle"
    active_backend: str = ""
    active_model: str = ""
    total: int = 0
    processed: int = 0
    analyzed: int = 0
    errors: int = 0
    current_album: str = ""
    message: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    elapsed_seconds: float = 0.0
    eta_seconds: Optional[float] = None
    avg_query_seconds: Optional[float] = None
    overall_avg_query_seconds: Optional[float] = None
    queries_completed: int = 0
    vram_telemetry: Dict[str, Any] = Field(default_factory=dict)


class AlbumStoryActItem(BaseModel):
    act_title: str = ""
    track_range: str = ""
    summary: str = ""


class AlbumLinkedTrackItem(BaseModel):
    track_id: int
    title: str
    artist: str
    track_order: int = 0
    role_in_album: str = ""
    duration_sec: float = 0.0
    user_play_count: int = 0
    user_rating: float = 0.0
    macro_theme_id: Optional[int] = None
    macro_theme_name: Optional[str] = None
    macro_theme_color: Optional[str] = None
    track_summary: str = ""
    key_quote: str = ""
    emotional_tone: str = ""
    is_synced: bool = False
    lyrics_source: str = ""
    language: str = ""


class LyricAlbumProfileItem(BaseModel):
    id: int
    artist_name: str
    album_name: str
    year: Optional[int] = None
    genre: str = ""
    macro_genre_id: int = 0
    macro_genre: str = ""
    clean_subgenres: List[str] = Field(default_factory=list)
    llm_status: str = "analyzed"
    llm_model: str = ""
    macro_theme_id: Optional[int] = None
    macro_theme_name: Optional[str] = None
    macro_theme_color: Optional[str] = None
    secondary_macro_theme_id: Optional[int] = None
    secondary_macro_theme_name: Optional[str] = None
    sub_topics: List[str] = Field(default_factory=list)
    concept_summary: str = ""
    narrative_arc: str = ""
    narrative_type: str = "thematic_cycle"
    full_story: str = ""
    story_acts: List[AlbumStoryActItem] = Field(default_factory=list)
    emotional_progression: str = ""
    recurring_motifs: List[str] = Field(default_factory=list)
    dominant_tone: str = ""
    album_valence: Optional[float] = None
    cohesion_score: Optional[float] = None
    track_count: int = 0
    total_scrobbles: int = 0
    played_tracks_count: int = 0
    listen_coverage_pct: float = 0.0
    avg_rating: Optional[float] = None
    rated_tracks_count: int = 0
    last_played_at: Optional[str] = None
    file_added_at: Optional[str] = None
    llm_analyzed_at: Optional[str] = None
    tracks: List[AlbumLinkedTrackItem] = Field(default_factory=list)


class LyricAlbumsListResponse(BaseModel):
    total: int
    items: List[LyricAlbumProfileItem] = Field(default_factory=list)


class LyricsCaptureStartRequest(BaseModel):
    limit: int = Field(default=500, ge=1, le=50000)
    use_lrclib: bool = True
    include_not_found: bool = False
    include_instrumental: bool = False
    force: bool = False
    track_ids: Optional[List[int]] = None
    chain_llm: bool = False
    llm_backend: str = "ollama"
    llm_model_name: Optional[str] = None
    llm_force: bool = False
    auto_cluster_topics: bool = True
    include_albums: bool = True
    album_limit: int = Field(default=10000, ge=1, le=10000)


class LyricsCaptureStatusResponse(BaseModel):
    is_running: bool = False
    is_paused: bool = False
    phase: str = "idle"
    total: int = 0
    processed: int = 0
    found: int = 0
    synced: int = 0
    instrumental_skipped: int = 0
    not_found: int = 0
    errors: int = 0
    current_track: str = ""
    message: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    elapsed_seconds: float = 0.0
    eta_seconds: Optional[float] = None
    avg_query_seconds: Optional[float] = None
    queries_completed: int = 0


class LyricsLLMStartRequest(BaseModel):
    limit: int = Field(default=500, ge=1, le=50000)
    backend: str = "ollama"  # "auto" | "ollama"
    model_name: Optional[str] = None
    force: bool = False
    auto_cluster_topics: bool = True
    track_ids: Optional[List[int]] = None
    include_albums: bool = True
    album_limit: int = Field(default=5000, ge=1, le=10000)
    use_album_context: bool = True


class LyricsLLMStatusResponse(BaseModel):
    is_running: bool = False
    is_paused: bool = False
    phase: str = "idle"
    active_backend: str = ""
    active_model: str = ""
    total: int = 0
    processed: int = 0
    analyzed: int = 0
    errors: int = 0
    queued_tracks: int = 0
    current_track: str = ""
    message: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    elapsed_seconds: float = 0.0
    eta_seconds: Optional[float] = None
    avg_query_seconds: Optional[float] = None
    overall_avg_query_seconds: Optional[float] = None
    queries_completed: int = 0
    vram_telemetry: Dict[str, Any] = Field(default_factory=dict)


class AlbumReprocessTracksResponse(BaseModel):
    album_id: int
    album_name: str
    artist_name: str
    queued_count: int
    already_queued_count: int = 0
    skipped_no_lyrics: int = 0
    appended_to_running: bool = False
    reanalyze_album: bool = False
    llm_status: LyricsLLMStatusResponse


class LyricsMacroTopicRef(BaseModel):
    id: int
    name: str
    track_count: int = 0


class LyricsMacroQuoteSample(BaseModel):
    text: str
    artist: str = ""
    title: str = ""


class LyricsMacroThemeStat(BaseModel):
    id: int
    slug: str
    name: str
    description: str
    color_hex: str
    track_count: int = 0
    avg_valence: float = 0.0
    avg_poetic_density: float = 0.0
    top_topics: List[str] = Field(default_factory=list)
    top_topic_items: List[LyricsMacroTopicRef] = Field(default_factory=list)
    top_artists: List[str] = Field(default_factory=list)
    artwork_track_ids: List[int] = Field(default_factory=list)
    sample_quote: Optional[LyricsMacroQuoteSample] = None
    sample_quotes: List[LyricsMacroQuoteSample] = Field(default_factory=list)


class LyricsTopicClusterItem(BaseModel):
    id: int
    name: str
    macro_theme_id: Optional[int] = None
    macro_theme_name: Optional[str] = None
    macro_theme_color: Optional[str] = None
    description: str = ""
    keywords: List[str] = Field(default_factory=list)
    track_count: int = 0


class LyricsDatabaseTrackItem(BaseModel):
    id: int
    title: str
    artist: str
    album: str = ""
    genre: str = ""
    macro_genre_id: int = 0
    macro_genre: str = ""
    clean_subgenres: List[str] = Field(default_factory=list)
    year: Optional[int] = None
    bpm: float = 0.0
    camelot_code: str = ""
    duration_sec: float = 0.0
    user_play_count: int = 0
    user_rating: float = 0.0
    last_played_at: Optional[str] = None
    file_added_at: Optional[str] = None
    lyrics_status: str = "pending"
    source: str = ""
    language: str = ""
    is_synced: bool = False
    llm_status: str = "pending"
    macro_theme_id: Optional[int] = None
    macro_theme_name: Optional[str] = None
    macro_theme_color: Optional[str] = None
    sub_topics: List[str] = Field(default_factory=list)
    summary: str = ""
    emotional_tone: str = ""
    lyric_valence: Optional[float] = None
    poetic_density: Optional[float] = None
    key_quote: str = ""
    lyrics_excerpt: str = ""


class LyricsDatabaseOverviewResponse(BaseModel):
    summary: LyricsLibrarySummary
    macro_themes: List[LyricsMacroThemeStat]
    topics: List[LyricsTopicClusterItem]


class LyricsDatabaseSearchResponse(BaseModel):
    total: int
    items: List[LyricsDatabaseTrackItem]


class LyricsChatMessage(BaseModel):
    role: str
    content: str


class LyricsChatRequest(BaseModel):
    query: str
    history: List[LyricsChatMessage] = Field(default_factory=list)
    backend: str = "auto"
    model_name: Optional[str] = None
    top_k: int = Field(default=40, ge=1, le=300)
    macro_theme_id: Optional[int] = None
    topic_id: Optional[int] = None
    active_galaxy_track_ids: Optional[List[int]] = None
    session_id: Optional[str] = None
    persist_session: bool = True


class LyricsChatMatchedTrack(BaseModel):
    id: int
    title: str
    artist: str
    album: str = ""
    genre: str = ""
    macro_genre_id: int = 0
    macro_genre: str = ""
    clean_subgenres: List[str] = Field(default_factory=list)
    year: Optional[int] = None
    bpm: float = 0.0
    camelot_code: str = ""
    macro_theme_id: Optional[int] = None
    macro_theme_name: Optional[str] = None
    macro_theme_color: Optional[str] = None
    sub_topics: List[str] = Field(default_factory=list)
    summary: str = ""
    emotional_tone: str = ""
    key_quote: str = ""
    lyric_valence: Optional[float] = None
    poetic_density: Optional[float] = None
    user_play_count: int = 0
    user_rating: float = 0.0
    file_added_at: Optional[str] = None
    last_played_at: Optional[str] = None
    is_live: bool = False
    score: float = 0.0


class LyricsChatResponse(BaseModel):
    answer: str
    matched_tracks: List[LyricsChatMatchedTrack] = Field(default_factory=list)
    matched_track_ids: List[int] = Field(default_factory=list)
    detected_filters: Dict[str, Any] = Field(default_factory=dict)
    retrieval_steps: List[str] = Field(default_factory=list)
    used_backend: str = ""
    used_model: str = ""
    latency_ms: float = 0.0
    truncated: bool = False
    session_id: Optional[str] = None
    session_title: Optional[str] = None


class ChatSessionSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    pinned: bool = False
    turn_count: int = 0
    last_model: str = ""


class ChatSessionListResponse(BaseModel):
    sessions: List[ChatSessionSummary] = Field(default_factory=list)


class ChatMessageRecord(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    query_text: str = ""
    matched_tracks: List[LyricsChatMatchedTrack] = Field(default_factory=list)
    matched_track_ids: List[int] = Field(default_factory=list)
    detected_filters: Dict[str, Any] = Field(default_factory=dict)
    retrieval_steps: List[str] = Field(default_factory=list)
    reasoning: str = ""
    used_backend: str = ""
    used_model: str = ""
    latency_ms: float = 0.0
    truncated: bool = False
    created_at: str


class ChatSessionDetailResponse(ChatSessionSummary):
    messages: List[ChatMessageRecord] = Field(default_factory=list)


class ChatSessionCreateRequest(BaseModel):
    title: Optional[str] = "Nueva conversación"


class ChatSessionUpdateRequest(BaseModel):
    title: Optional[str] = None
    pinned: Optional[bool] = None


class ChatSessionPruneRequest(BaseModel):
    older_than_days: int = Field(default=30, ge=1, le=3650)


class ChatSessionPruneResponse(BaseModel):
    deleted_count: int = 0
    older_than_days: int = 30


class LyricsInitialSuggestionsResponse(BaseModel):
    questions: List[str] = Field(default_factory=list)
    total_corpus: int = 0


class LyricsChatFollowupRequest(BaseModel):
    query: str
    answer: str = ""
    matched_tracks: List[LyricsChatMatchedTrack] = Field(default_factory=list)
    detected_filters: Dict[str, Any] = Field(default_factory=dict)
    retrieval_steps: List[str] = Field(default_factory=list)
    previous_questions: List[str] = Field(default_factory=list)
    previous_suggestions: List[str] = Field(default_factory=list)
    backend: str = "auto"
    model_name: Optional[str] = None


class LyricsChatFollowupResponse(BaseModel):
    questions: List[str] = Field(default_factory=list)
    used_backend: str = ""
    used_model: str = ""
    latency_ms: float = 0.0


class LyricsSettingsResponse(BaseModel):
    llm_backend: str = "ollama"
    ollama_base_url: str = "http://localhost:1234/v1"
    ollama_model: str = "qwen/qwen3.5-9b"
    context_window: int = 65536
    has_llm_api_key: bool = False
    llm_api_key_masked: str = ""
    has_genius_token: bool = False
    genius_token_masked: str = ""
    ollama_reachable: bool = False
    ollama_available_models: List[str] = Field(default_factory=list)
    vram_telemetry: Dict[str, Any] = Field(default_factory=dict)
    backend_hostname: str = ""
    backend_host_ip: str = ""
    extra_llm_endpoints: List[Dict[str, str]] = Field(default_factory=list)


class LyricsSettingsUpdateRequest(BaseModel):
    llm_backend: Optional[str] = None
    ollama_base_url: Optional[str] = None
    ollama_model: Optional[str] = None
    context_window: Optional[int] = Field(default=None, ge=4096, le=262144)
    llm_api_key: Optional[str] = None
    genius_access_token: Optional[str] = None


class GeniusLookupResponse(BaseModel):
    track_id: int
    has_token: bool = False
    matched: bool = False
    genius_song_id: Optional[int] = None
    genius_title: str = ""
    genius_artist: str = ""
    genius_url: str = ""
    search_url: str = ""
    lyrics_state: str = ""
    message: str = ""


class ManualLyricsUpdateRequest(BaseModel):
    lyrics_text: str = ""
    clean_genius_noise: bool = True
    language: Optional[str] = None
    save_sidecar: bool = False
    embed_in_file: bool = True
    mark_instrumental: bool = False


class ArtworkCacheSummary(BaseModel):
    """Resumen de cobertura y almacenamiento en disco de las previews WebP de carátulas."""

    total_tracks: int = 0
    cached_total: int = 0
    cached_found: int = 0
    cached_none: int = 0
    pending_tracks: int = 0
    unique_artworks: int = 0
    disk_bytes: int = 0
    sm_max_px: int = 128
    md_max_px: int = 320


class ArtworkPrecacheStartRequest(BaseModel):
    """Parámetros opcionales para el pre-procesado masivo de previews de carátulas."""

    force_refresh: bool = False
    workers: int = Field(default=6, ge=1, le=12)


class ArtworkPrecacheStatusResponse(BaseModel):
    """Estado en tiempo real del pre-procesado de previews WebP de carátulas."""

    state: str = "IDLE"
    is_running: bool = False
    is_paused: bool = False
    force_refresh: bool = False
    total_targets: int = 0
    processed: int = 0
    found: int = 0
    missing_art: int = 0
    unavailable: int = 0
    errors: int = 0
    progress_pct: float = 0.0
    items_per_sec: float = 0.0
    eta_seconds: Optional[float] = None
    current_track: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    last_error: Optional[str] = None
    summary: ArtworkCacheSummary = Field(default_factory=ArtworkCacheSummary)


# =============================================================================
# DESCUBRIMIENTO Y RECOMENDACIONES HÍBRIDAS (LAST.FM + MERT/CLAP + PREVIEWS)
# =============================================================================


class RecommendationGraphSummary(BaseModel):
    seed_artists_cached: int = 0
    similar_artist_links: int = 0
    similar_track_links: int = 0
    top_releases_cached: int = 0
    top_tracks_cached: int = 0
    station_tracks_cached: int = 0
    last_graph_sync_at: Optional[str] = None


class RecommendationGraphSyncStartRequest(BaseModel):
    seed_window: str = "180d"
    max_seed_artists: int = Field(default=60, ge=10, le=150)
    max_seed_tracks: int = Field(default=45, ge=0, le=150)
    include_station: bool = True
    force_refresh: bool = False


class RecommendationGraphSyncStatusResponse(BaseModel):
    state: str = "IDLE"
    is_running: bool = False
    is_paused: bool = False
    phase: str = "idle"
    processed: int = 0
    total: int = 0
    progress_pct: float = 0.0
    similar_artists_saved: int = 0
    similar_tracks_saved: int = 0
    top_releases_saved: int = 0
    top_tracks_saved: int = 0
    station_tracks_saved: int = 0
    current_item: str = ""
    elapsed_seconds: float = 0.0
    avg_query_seconds: Optional[float] = None
    eta_seconds: Optional[float] = None
    last_error: Optional[str] = None
    has_api_key: bool = False
    username: str = ""
    graph_summary: RecommendationGraphSummary = Field(default_factory=RecommendationGraphSummary)


class RecommendationCardItem(BaseModel):
    entity_key: str
    scope: Literal["local", "external"] = "local"
    entity_type: Literal["artist", "album", "track"] = "track"
    badge_kind: str = "recommended_track"
    artist: str
    title: str = ""
    album: str = ""
    genre: str = ""
    macro_genre_id: int = 0
    macro_genre: str = ""
    clean_subgenres: List[str] = Field(default_factory=list)
    year: Optional[int] = None
    duration_sec: float = 0.0
    score: float = 0.0
    social_score: float = 0.0
    acoustic_score: float = 0.0
    reason_primary: str = ""
    reason_secondary: str = ""
    similar_to: List[str] = Field(default_factory=list)
    artwork_track_id: Optional[int] = None
    cover_url: str = ""
    preview_url: str = ""
    representative_track_id: Optional[int] = None
    track_ids: List[int] = Field(default_factory=list)
    total_tracks: int = 0
    unheard_tracks: int = 0
    user_play_count: int = 0
    plex_view_count: int = 0
    user_rating: float = 0.0
    last_played_at: Optional[str] = None
    wishlist_status: Optional[str] = None
    external_links: Dict[str, str] = Field(default_factory=dict)


class RecommendationListResponse(BaseModel):
    scope: Literal["local", "external"] = "local"
    category: str = "all"
    seed_window: str = "180d"
    graph_synced: bool = False
    latency_ms: float = 0.0
    counts_by_category: Dict[str, int] = Field(default_factory=dict)
    library_kpis: Dict[str, Any] = Field(default_factory=dict)
    items: List[RecommendationCardItem] = Field(default_factory=list)


class RecommendationEntityTrackItem(BaseModel):
    track_number: int = 1
    disc_number: int = 1
    title: str
    artist: str
    album: str = ""
    duration_sec: float = 0.0
    local_track_id: Optional[int] = None
    user_play_count: int = 0
    plex_view_count: int = 0
    user_rating: float = 0.0
    preview_url: str = ""


class RecommendationEntityDetailResponse(BaseModel):
    scope: Literal["local", "external"] = "local"
    entity_type: str = "album"
    artist: str
    album: str = ""
    year: Optional[int] = None
    artwork_track_id: Optional[int] = None
    cover_url: str = ""
    preview_url: str = ""
    source: str = ""
    external_links: Dict[str, str] = Field(default_factory=dict)
    tracks: List[RecommendationEntityTrackItem] = Field(default_factory=list)


class ExternalPreviewResolveRequest(BaseModel):
    entity_type: Literal["track", "album", "artist"] = "track"
    artist: str
    title: str = ""
    album: str = ""
    force_refresh: bool = False


class ExternalPreviewResolveResponse(BaseModel):
    cache_key: str
    entity_type: str
    artist: str
    title: str = ""
    album: str = ""
    preview_url: str = ""
    cover_url: str = ""
    duration_sec: int = 0
    release_year: Optional[int] = None
    source: str = ""
    tracklist: List[Dict[str, Any]] = Field(default_factory=list)
    external_links: Dict[str, str] = Field(default_factory=dict)
    cached: bool = False


class RecommendationFeedbackRequest(BaseModel):
    entity_type: Literal["track", "album", "artist"] = "track"
    status: Literal["wishlist", "acquired", "dismissed", "snoozed", "clear"]
    artist: str
    title: str = ""
    album: str = ""
    entity_key: Optional[str] = None
    cover_url: str = ""
    local_track_id: Optional[int] = None
    notes: str = ""
    reason_summary: str = ""
    snooze_days: int = Field(default=30, ge=1, le=365)


class RecommendationWishlistItem(BaseModel):
    entity_key: str
    entity_type: str
    status: str
    artist: str
    title: str = ""
    album: str = ""
    cover_url: str = ""
    artwork_track_id: Optional[int] = None
    local_track_id: Optional[int] = None
    track_ids: List[int] = Field(default_factory=list)
    notes: str = ""
    reason_summary: str = ""
    external_links: Dict[str, str] = Field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


class RecommendationWishlistResponse(BaseModel):
    newly_reconciled: int = 0
    wishlist_count: int = 0
    acquired_count: int = 0
    dismissed_count: int = 0
    items: List[RecommendationWishlistItem] = Field(default_factory=list)


class RecommendationM3uExportRequest(BaseModel):
    track_ids: List[int] = Field(default_factory=list)
    playlist_name: str = "recomendaciones_sonic_anima"


class NewReleasesSyncStartRequest(BaseModel):
    seed_window: str = "180d"
    max_artists: int = Field(default=90, ge=12, le=160)
    force_refresh: bool = False


class NewReleasesSyncStatusResponse(BaseModel):
    state: str = "IDLE"
    is_running: bool = False
    processed: int = 0
    total: int = 0
    progress_pct: float = 0.0
    releases_saved: int = 0
    upcoming_saved: int = 0
    current_artist: str = ""
    elapsed_seconds: float = 0.0
    last_error: Optional[str] = None
    artists_checked: int = 0
    out_now_cached: int = 0
    upcoming_cached: int = 0
    last_sync_at: Optional[str] = None


class NewReleaseItem(BaseModel):
    entity_key: str
    scope: Literal["local", "external"] = "external"
    entity_type: Literal["album", "track"] = "album"
    record_type: Literal["album", "ep", "single"] = "album"
    release_status: Literal["out_now", "coming_soon"] = "out_now"
    origin: Literal["scrobbled", "similar"] = "scrobbled"
    artist: str
    title: str = ""
    album: str = ""
    release_date: str = ""
    days_from_today: int = 0
    track_count: int = 0
    score: float = 0.0
    reason_primary: str = ""
    reason_secondary: str = ""
    similar_to: List[str] = Field(default_factory=list)
    in_library: bool = False
    artwork_track_id: Optional[int] = None
    representative_track_id: Optional[int] = None
    track_ids: List[int] = Field(default_factory=list)
    user_play_count: int = 0
    user_rating: float = 0.0
    cover_url: str = ""
    preview_url: str = ""
    wishlist_status: Optional[str] = None
    external_links: Dict[str, str] = Field(default_factory=dict)


class NewReleasesListResponse(BaseModel):
    release_tab: Literal["out_now", "coming_soon"] = "out_now"
    source_filter: str = "all"
    record_types: str = "all"
    recency_days: int = 120
    sort_by: str = "release_date"
    seed_window: str = "180d"
    latency_ms: float = 0.0
    out_now_count: int = 0
    coming_soon_count: int = 0
    candidate_artists_count: int = 0
    sync_status: NewReleasesSyncStatusResponse = Field(default_factory=NewReleasesSyncStatusResponse)
    items: List[NewReleaseItem] = Field(default_factory=list)
    coming_soon_preview: List[NewReleaseItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Taxonomía Jerárquica de Géneros (2 niveles vía LM Studio)
# ---------------------------------------------------------------------------


class GenreTaxonomyDistributionItem(BaseModel):
    id: int
    slug: str
    name: str
    color_hex: str
    description: str = ""
    track_count: int = 0
    album_count: int = 0
    top_subgenres: List[str] = Field(default_factory=list)


class GenreTaxonomySummaryResponse(BaseModel):
    total_tracks: int = 0
    classified_tracks: int = 0
    pending_tracks: int = 0
    total_albums: int = 0
    classified_albums: int = 0
    pending_albums: int = 0
    raw_distinct_genres: int = 0
    clean_distinct_subgenres: int = 0
    last_analyzed_at: Optional[str] = None
    distribution: List[GenreTaxonomyDistributionItem] = Field(default_factory=list)


class GenreTaxonomyStartRequest(BaseModel):
    force: bool = False
    max_albums: Optional[int] = Field(default=None, ge=1, le=50000)
    model: Optional[str] = None
    base_url: Optional[str] = None
    concurrency: int = Field(default=1, ge=1, le=4)


class GenreTaxonomyStatusResponse(BaseModel):
    state: str = "IDLE"
    is_running: bool = False
    is_paused: bool = False
    processed_albums: int = 0
    total_albums: int = 0
    classified_tracks: int = 0
    failed_albums: int = 0
    progress_pct: float = 0.0
    current_album: str = ""
    model_used: str = ""
    elapsed_seconds: float = 0.0
    avg_query_seconds: Optional[float] = None
    eta_seconds: Optional[float] = None
    last_error: Optional[str] = None
    llm_reachable: bool = False
    llm_base_url: str = ""
    available_models: List[str] = Field(default_factory=list)
    summary: Optional[GenreTaxonomySummaryResponse] = None


# ---------------------------------------------------------------------------
# Asesor Explicativo Bajo Demanda en Descubrimiento & Joyas Olvidadas
# ---------------------------------------------------------------------------


class DiscoverAdvisorExplainRequest(BaseModel):
    entity_key: str
    scope: Literal["local", "external"] = "local"
    entity_type: Literal["artist", "album", "track"] = "track"
    badge_kind: str = ""
    artist: str
    title: str = ""
    album: str = ""
    genre: str = ""
    macro_genre_id: int = 0
    macro_genre: str = ""
    clean_subgenres: List[str] = Field(default_factory=list)
    year: Optional[int] = None
    score: float = 0.0
    social_score: float = 0.0
    acoustic_score: float = 0.0
    reason_primary: str = ""
    reason_secondary: str = ""
    similar_to: List[str] = Field(default_factory=list)
    representative_track_id: Optional[int] = None
    track_ids: List[int] = Field(default_factory=list)
    user_play_count: int = 0
    plex_view_count: int = 0
    user_rating: float = 0.0
    last_played_at: Optional[str] = None
    seed_window: str = "180d"
    model: Optional[str] = None
    force_refresh: bool = False


class DiscoverAdvisorExplainResponse(BaseModel):
    entity_key: str
    headline: str
    explanation: str
    listening_tip: str = ""
    connection_points: List[str] = Field(default_factory=list)
    model_used: str = ""
    latency_ms: float = 0.0
    cached: bool = False


class DiscoverAdvisorBriefingCandidate(BaseModel):
    entity_key: str
    entity_type: Literal["artist", "album", "track"] = "track"
    badge_kind: str = ""
    artist: str
    title: str = ""
    album: str = ""
    genre: str = ""
    score: float = 0.0
    reason_primary: str = ""
    similar_to: List[str] = Field(default_factory=list)
    unheard_tracks: int = 0
    user_play_count: int = 0
    user_rating: float = 0.0


class DiscoverAdvisorBriefingRequest(BaseModel):
    scope: Literal["local", "external"] = "local"
    category: str = "all"
    seed_window: str = "180d"
    items: List[DiscoverAdvisorBriefingCandidate] = Field(default_factory=list)
    model: Optional[str] = None
    force_refresh: bool = False


class DiscoverAdvisorPickItem(BaseModel):
    entity_key: str
    label: str
    pitch: str


class DiscoverAdvisorBriefingResponse(BaseModel):
    title: str
    taste_pulse: str
    top_picks: List[DiscoverAdvisorPickItem] = Field(default_factory=list)
    forgotten_spotlight: Optional[DiscoverAdvisorPickItem] = None
    model_used: str = ""
    latency_ms: float = 0.0
    cached: bool = False


# ---------------------------------------------------------------------------
# Pestaña Experimentos: Puente Sonoro (Transición A -> B)
# ---------------------------------------------------------------------------

TransitionModeType = Literal["hybrid", "neural", "dj_flow", "lyrical_mood"]


class ExperimentTrackPickerItem(BaseModel):
    id: int
    title: str
    artist: str
    album: str = ""
    genre: str = ""
    macro_genre: str = ""
    year: Optional[int] = None
    duration_sec: float = 0.0
    bpm: float = 0.0
    camelot_code: str = ""
    has_mert: bool = False
    has_clap: bool = False
    has_lyrics: bool = False


class TrackTransitionRequest(BaseModel):
    start_track_id: int
    end_track_id: int
    steps: int = Field(default=5, ge=1, le=25)
    mode: TransitionModeType = "hybrid"
    avoid_same_artist: bool = True
    excluded_track_ids: List[int] = Field(default_factory=list)


class TransitionStepDiagnostics(BaseModel):
    overall_coherence: float = 0.0
    acoustic_sim: float = 0.0
    bpm_delta: Optional[float] = None
    camelot_relation: str = ""
    lyric_sim: Optional[float] = None
    bridge_note: str = ""


class TransitionTrackStepItem(BaseModel):
    track_id: int
    position_index: int
    role: Literal["start", "bridge", "end"]
    progress_pct: float = 0.0
    title: str
    artist: str
    album: str = ""
    genre: str = ""
    macro_genre: str = ""
    year: Optional[int] = None
    duration_sec: float = 0.0
    bpm: float = 0.0
    camelot_code: str = ""
    musical_key: str = ""
    energy: float = 0.5
    brightness: float = 0.5
    lufs: Optional[float] = None
    lyric_valence: Optional[float] = None
    macro_theme: str = ""
    user_play_count: int = 0
    user_rating: float = 0.0
    step_from_prev: Optional[TransitionStepDiagnostics] = None


class TrackTransitionResponse(BaseModel):
    start_track_id: int
    end_track_id: int
    requested_steps: int
    actual_steps: int
    mode: TransitionModeType = "hybrid"
    avoid_same_artist: bool = True
    direct_similarity: float = 0.0
    mean_step_coherence: float = 0.0
    min_step_coherence: float = 0.0
    total_duration_sec: float = 0.0
    modalities_used: List[str] = Field(default_factory=list)
    execution_time_ms: float = 0.0
    items: List[TransitionTrackStepItem] = Field(default_factory=list)


class ExperimentDissimilarTrackResponse(BaseModel):
    track: ExperimentTrackPickerItem
    similarity: float = 0.0
    mode: TransitionModeType = "hybrid"
    modalities_used: List[str] = Field(default_factory=list)


class SystemMetricsResponse(BaseModel):
    """Telemetría en tiempo real de recursos de hardware del servidor."""

    hostname: str
    timestamp: float
    cpu_pct: float
    cpu_cores: Optional[int] = None
    ram_free_gb: float
    ram_total_gb: float
    ram_used_pct: float
    gpu_available: bool = False
    gpu_name: Optional[str] = None
    gpu_util_pct: Optional[float] = None
    vram_free_gb: Optional[float] = None
    vram_total_gb: Optional[float] = None
    vram_used_pct: Optional[float] = None
    gpu_temp_c: Optional[int] = None



class DuplicateScanRequest(BaseModel):
    space: Literal["clap", "mert", "hybrid"] = "clap"
    min_similarity: float = Field(default=0.94, ge=0.80, le=0.9999)
    max_groups: int = Field(default=150, ge=1, le=500)
    same_artist_only: bool = False
    category_filter: Optional[str] = None


class DuplicateTrackMember(BaseModel):
    id: int
    title: str
    artist: str
    album: str = ""
    genre: str = ""
    format: str = ""
    bitrate_kbps: Optional[int] = None
    sample_rate: Optional[int] = None
    bit_depth: Optional[int] = None
    file_size_bytes: int = 0
    duration_sec: float = 0.0
    is_live: bool = False
    user_rating: float = 0.0
    user_play_count: int = 0
    similarity: float = 1.0
    is_keeper: bool = False


class DuplicateTrackGroup(BaseModel):
    group_id: str
    relationship_type: str
    max_similarity: float
    recommended_keeper_id: int
    reclaimable_bytes: int = 0
    members: List[DuplicateTrackMember] = Field(default_factory=list)


class DuplicateScanResponse(BaseModel):
    space: str
    min_similarity: float
    scanned_tracks: int
    total_groups: int
    reclaimable_bytes: int = 0
    category_counts: Dict[str, int] = Field(default_factory=dict)
    execution_time_ms: float = 0.0
    groups: List[DuplicateTrackGroup] = Field(default_factory=list)
