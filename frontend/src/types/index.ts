export type PresetType = "FAST" | "DEEP";
export type ReanalysisPolicy = "UNANALYZED_ONLY" | "UPGRADE_QUALITY";
export type AlgorithmType = "tsne" | "umap" | "pca" | "manual";
export type ScalingType = "linear" | "robust" | "logarithmic";
export type FeatureSpaceType = "hybrid" | "mert_only" | "clap_only" | "deep_only" | "dsp_only" | "ultra_hybrid";
export type ColormapName = "viridis" | "cyberpunk" | "inferno" | "ocean" | "sunset" | "coolwarm" | "rainbow";
export type CameraProjectionType = "perspective" | "orthographic";
export type SphereFilterMode = "visual" | "acoustic";
export type ClusteringSpaceType = "spatial_3d" | "latent_nd";
export type ClusteringMethodType = "hdbscan" | "kmeans";

export interface AcousticNeighborTrack {
  id: number;
  title: string;
  artist: string;
  album: string;
  genre: string;
  format: string;
  distance: number;
  similarity_pct: number;
  x: number;
  y: number;
  z: number;
}

export interface TrackSimilarityResponse {
  track_id: number;
  total_tracks: number;
  feature_space: FeatureSpaceType;
  scaling: ScalingType;
  closest: AcousticNeighborTrack[];
  furthest: AcousticNeighborTrack[];
  distances: number[];
}

export interface StatisticalSummary {
  mean: number;
  std: number;
  median: number;
  p10: number;
  p90: number;
}

export interface TrackSummaryNode {
  id: number;
  file_path: string;
  title: string;
  artist: string;
  album: string;
  genre: string;
  year?: number | null;
  format: string;
  bitrate_kbps?: number | null;
  sample_rate?: number | null;
  preset_analyzed: string;
  preset_level: number;
  partial_hash?: string;
  camelot_code?: string;
  musical_key?: string;
  is_live?: number;
  is_instrumental?: number;
  user_play_count?: number;
  last_played_at?: string | null;
  file_added_at?: string | null;
  user_rating?: number;
  lyrics_status?: string;
  lyric_macro_theme_id?: number;
  macro_genre_id?: number;
  macro_genre?: string;
  clean_subgenres?: string[];
  x: number;
  y: number;
  z: number;
  metrics: Record<string, number>;
}

export interface TrackScrobbleEvent {
  id: number;
  timestamp_epoch: number;
  timestamp_iso: string;
  album?: string;
}

export interface TrackDetailResponse {
  id: number;
  file_path: string;
  title: string;
  artist: string;
  album: string;
  genre: string;
  macro_genre_id?: number;
  macro_genre?: string;
  clean_subgenres?: string[];
  year?: number | null;
  format: string;
  bitrate_kbps?: number | null;
  sample_rate?: number | null;
  bit_depth?: number | null;
  channels?: number | null;
  status: string;
  preset_analyzed: string;
  preset_level: number;
  partial_hash?: string;
  camelot_code?: string;
  musical_key?: string;
  is_live?: number;
  is_instrumental?: number;
  user_play_count?: number;
  last_played_at?: string | null;
  file_added_at?: string | null;
  user_rating?: number;
  plex_view_count?: number;
  plex_last_viewed_at?: string | null;
  analyzed_at?: string | null;
  scalar_metrics: Record<string, number>;
  statistical_metrics: Record<string, StatisticalSummary>;
  external_metadata: ProvenanceMetadata;
  lyrics_data?: TrackLyricsDetailResponse | null;
  recent_scrobbles?: TrackScrobbleEvent[];
}

export interface ProjectionRequest {
  algorithm: AlgorithmType;
  dimensions: 2 | 3;
  scaling: ScalingType;
  feature_space: FeatureSpaceType;
  axis_x: string;
  axis_y: string;
  axis_z: string;
  perplexity: number;
  n_neighbors: number;
  min_dist: number;
  use_demo_if_empty: boolean;
  demo_count: number;
  coords_only?: boolean;
  cached_count?: number;
  cached_is_demo?: boolean;
  force_refresh?: boolean;
  allow_compute?: boolean;
}

export interface ProjectionResponse {
  is_demo_data: boolean;
  total_points: number;
  algorithm: AlgorithmType;
  dimensions: number;
  scaling: ScalingType;
  feature_space: FeatureSpaceType;
  deep_tracks_count?: number;
  embedding_dim?: number;
  available_metrics: string[];
  nodes: TrackSummaryNode[];
  coords?: number[][] | null;
  not_precomputed?: boolean;
}

export interface AnalysisProgressResponse {
  state: "IDLE" | "SCANNING" | "RUNNING" | "PAUSED" | "STOPPING" | "COMPLETED" | "ERROR";
  auto_precompute?: boolean;
  folder_path?: string | null;
  last_folder_path?: string | null;
  recent_folders?: string[];
  active_preset?: PresetType | null;
  policy?: ReanalysisPolicy | null;
  max_tracks?: number | null;
  total_discovered: number;
  queued_for_job: number;
  processed_in_job: number;
  skipped_in_job: number;
  failed_in_job: number;
  current_file?: string | null;
  tracks_per_sec: number;
  gpu_available: boolean;
  gpu_device_name?: string | null;
  neural_model_name?: string | null;
  neural_model_ready?: boolean;
  library_counts: {
    total?: number;
    completed?: number;
    pending?: number;
    errors?: number;
    preset_fast?: number;
    preset_normal?: number;
    preset_deep?: number;
  };
  recent_tracks: Array<{
    file_name: string;
    title: string;
    artist: string;
    format: string;
    preset: string;
    duration_sec?: number;
    bpm?: number;
    beat_stability?: number;
    beats_per_bar?: number;
    meter_complexity?: number;
    camelot_code?: string;
    musical_key?: string;
    is_live?: boolean;
    is_instrumental?: boolean;
    spectral_centroid_mean?: number;
    rms_energy_mean?: number;
    clap_temporal_variation?: number;
  }>;
  last_error?: string | null;
}

export interface PrecomputeStatusResponse {
  is_active: boolean;
  status: "IDLE" | "RUNNING" | "COMPLETED" | "CANCELLED" | "ERROR";
  total_combinations: number;
  completed_combinations: number;
  current_index: number;
  current_combination?: {
    algorithm: AlgorithmType;
    scaling: ScalingType;
    feature_space: FeatureSpaceType;
    step?: "projection" | "constellations";
  } | null;
  elapsed_seconds: number;
  eta_seconds?: number | null;
  cached_count: number;
  total_count: number;
  matrix: Record<string, Record<string, Record<string, boolean>>>;
  constellation_matrix?: Record<string, Record<string, Record<string, boolean>>>;
  constellations_cached_count?: number;
  error_message?: string | null;
  last_finished_at?: string | null;
}

export interface StartPrecomputeRequest {
  algorithms?: AlgorithmType[];
  scalings?: ScalingType[];
  feature_spaces?: FeatureSpaceType[];
  force_refresh?: boolean;
  include_constellations?: boolean;
  full_constellation_sweep?: boolean;
}

export interface ConstellationSweepSpaceStats {
  hdbscan_cached: number;
  hdbscan_total: number;
  kmeans_cached: number;
  kmeans_total: number;
  total_cached: number;
  total: number;
  pct: number;
}

export interface ConstellationSweepStats {
  spatial_3d?: ConstellationSweepSpaceStats;
  latent_nd?: ConstellationSweepSpaceStats;
  overall_cached: number;
  overall_total: number;
  overall_pct: number;
}

export interface ConstellationSweepRequest {
  algorithm?: AlgorithmType;
  dimensions?: 2 | 3;
  scaling?: ScalingType;
  feature_space?: FeatureSpaceType;
  axis_x?: string;
  axis_y?: string;
  axis_z?: string;
  spaces?: ClusteringSpaceType[];
  methods?: ClusteringMethodType[];
  force_refresh?: boolean;
}

export interface ConstellationSweepStatusResponse {
  is_active: boolean;
  status: "IDLE" | "RUNNING" | "COMPLETED" | "CANCELLED" | "ERROR";
  total_steps: number;
  completed_steps: number;
  current_step_label?: string | null;
  elapsed_seconds: number;
  eta_seconds?: number | null;
  error_message?: string | null;
  stats: ConstellationSweepStats;
}

export interface AudioWaveformResponse {
  track_id: number;
  available: boolean;
  reason?: string | null;
  duration_sec: number;
  format: string;
  points: number;
  peaks: number[];
}

export interface ConstellationRequest {
  algorithm: AlgorithmType;
  dimensions: 2 | 3;
  scaling: ScalingType;
  feature_space: FeatureSpaceType;
  axis_x: string;
  axis_y: string;
  axis_z: string;
  perplexity: number;
  n_neighbors: number;
  min_dist: number;
  use_demo_if_empty: boolean;
  demo_count: number;
  clustering_space: ClusteringSpaceType;
  clustering_method: ClusteringMethodType;
  min_cluster_size: number;
  n_clusters: number;
  assign_noise: boolean;
  core_percentile: number;
  force_refresh?: boolean;
  allow_compute?: boolean;
}

export interface ConstellationClusterSummary {
  cluster_id: number;
  name: string;
  short_label: string;
  color: string;
  track_count: number;
  pct_of_library: number;
  centroid: number[];
  bounding_radius: number;
  clap_descriptor: string;
  clap_score: number;
  dominant_genre: string;
  top_genres: Array<{ genre: string; count: number; pct: number }>;
  top_artists: Array<{ artist: string; count: number }>;
  metrics_summary: {
    bpm_median: number;
    centroid_mean: number;
    lufs_mean: number;
    harmonic_ratio_mean: number;
    percussive_ratio_mean?: number;
    tonal_strength_mean?: number;
    dynamic_range_db_mean?: number;
    onset_density_per_sec_mean?: number;
  };
  hull_positions: number[];
  hull_edges: number[];
  mst_segments: number[];
}

export interface ConstellationResponse {
  is_demo_data: boolean;
  total_tracks: number;
  clustered_tracks: number;
  noise_tracks: number;
  clustering_space: ClusteringSpaceType;
  clustering_method: ClusteringMethodType;
  clap_zero_shot_active: boolean;
  clusters: ConstellationClusterSummary[];
  node_cluster_ids: number[];
  not_precomputed?: boolean;
}

export type EnrichmentMode = "UNENRICHED_ONLY" | "MISSING_GENRE_ONLY" | "ALL_TRACKS";

export interface EnrichmentStartRequest {
  mode: EnrichmentMode;
  max_tracks?: number | null;
  override_genre?: boolean;
  override_year?: boolean;
}

export interface EnrichmentProgressResponse {
  state: string;
  mode: string;
  total_candidates: number;
  processed_tracks: number;
  enriched_tracks: number;
  failed_tracks: number;
  cached_albums_hit: number;
  api_calls_musicbrainz: number;
  api_calls_lastfm: number;
  current_artist?: string | null;
  current_album?: string | null;
  current_track?: string | null;
  tracks_per_sec: number;
  last_error?: string | null;
  has_lastfm_key: boolean;
  library_summary: {
    total_completed: number;
    enriched_count: number;
    missing_enrichment: number;
    has_genre_count: number;
    missing_genre_count: number;
    has_year_count: number;
    missing_year_count: number;
  };
}

export interface LastFmLibrarySummary {
  total_scrobbles: number;
  matched_scrobbles: number;
  unmatched_scrobbles: number;
  tracks_with_plays: number;
  last_scrobble_at?: string | null;
  last_sync_at?: string | null;
  relinked_scrobbles?: number;
}

export interface LastFmSettingsResponse {
  has_key: boolean;
  key_masked: string;
  username?: string;
  has_username?: boolean;
  traza_enabled?: boolean;
  traza_url?: string;
  summary?: LastFmLibrarySummary;
}

export interface TrazaSyncSummary {
  completed_tracks: number;
  linked_tracks: number;
  last_scrobble_cursor: number;
  last_features_push_at?: string | null;
  last_ratings_sync_ts: number;
}

export interface TrazaSettingsResponse {
  is_configured: boolean;
  url: string;
  has_token: boolean;
  token_masked: string;
  summary?: TrazaSyncSummary;
}

export interface TrazaTestResponse {
  ok: boolean;
  message: string;
  status?: Record<string, unknown>;
}

export interface TrazaFeaturesPushResponse {
  ok: boolean;
  sent: number;
  matched: number;
  unmatched: number;
  linked_tracks: number;
  completed_tracks: number;
}

export type LastFmSyncMode = "INCREMENTAL" | "RECENT" | "FULL";

export interface LastFmSyncStatusResponse {
  state: "IDLE" | "RUNNING" | "PAUSED" | "COMPLETED" | "STOPPED" | "ERROR" | string;
  mode: LastFmSyncMode | string;
  window_months?: number | null;
  phase: string;
  current_page: number;
  total_pages: number;
  scrobbles_fetched: number;
  scrobbles_inserted: number;
  scrobbles_matched: number;
  scrobbles_removed?: number;
  items_per_sec: number;
  elapsed_seconds: number;
  eta_seconds?: number | null;
  last_error?: string | null;
  has_api_key: boolean;
  username: string;
  traza_enabled?: boolean;
  traza_url?: string;
  summary: LastFmLibrarySummary;
}

export type PlexSourceMode = "api" | "sqlite";

export interface PlexLibrarySummary {
  total_plex_items: number;
  matched_plex_items: number;
  unmatched_plex_items: number;
  rated_plex_items: number;
  rated_tracks_local: number;
  stars_5_count: number;
  stars_4plus_count: number;
  avg_rating: number;
  last_sync_at?: string | null;
  source_mode?: PlexSourceMode | string;
  relinked_count?: number;
  matched_by_path?: number;
  matched_by_metadata?: number;
}

export interface PlexSettingsResponse {
  source_mode: PlexSourceMode | string;
  server_url: string;
  has_token: boolean;
  token_masked: string;
  db_path: string;
  is_configured: boolean;
  summary?: PlexLibrarySummary;
}

export interface PlexTestResponse {
  ok: boolean;
  mode: PlexSourceMode | string;
  server_name?: string;
  music_sections?: Array<{ key: string; title: string }>;
  total_tracks?: number;
  rated_tracks?: number;
  message: string;
}

export interface PlexSyncStatusResponse {
  state: "IDLE" | "RUNNING" | "COMPLETED" | "STOPPED" | "ERROR" | string;
  source_mode: PlexSourceMode | string;
  phase: string;
  tracks_scanned: number;
  rated_tracks_found: number;
  tracks_matched: number;
  matched_by_path: number;
  matched_by_metadata: number;
  elapsed_seconds: number;
  last_error?: string | null;
  is_configured: boolean;
  server_url: string;
  has_token: boolean;
  db_path: string;
  summary: PlexLibrarySummary;
}

export interface TrackRatingUpdateResponse {
  track_id: number;
  user_rating: number;
  plex_synced: boolean;
  traza_synced?: boolean;
  plex_rating_key?: string | null;
  message: string;
}

export type ListeningFilterMode =
  | "all"
  | "plex_5"
  | "plex_4plus"
  | "top"
  | "played"
  | "unplayed";

export type PipelinePhaseState = "pending" | "running" | "completed" | "skipped" | "paused";

export interface PipelinePhaseInfo {
  id: string;
  title: string;
  subtitle: string;
  state: PipelinePhaseState;
  processed: number;
  total: number;
  speed?: number;
  progress_pct: number;
  artwork_cached_total?: number;
  artwork_cached_found?: number;
  substep?: string;
  note?: string;
  lyrics_found?: number;
  lyrics_synced?: number;
  lyrics_pending?: number;
  llm_analyzed?: number;
  llm_pending?: number;
  total_topics?: number;
  macro_themes_populated?: number;
  albums_analyzed?: number;
  albums_eligible?: number;
}

export interface PipelineCurrentItem {
  phase: string;
  title: string;
  artist: string;
  format?: string;
  bpm?: number;
  lufs?: number;
  album?: string;
  cached_hits?: number;
  speed?: number;
  detail?: string;
}

export interface PipelineStatusResponse {
  state: "IDLE" | "RUNNING" | "PAUSED" | "STOPPING" | "COMPLETED" | "ERROR";
  folder_path?: string | null;
  preset: PresetType;
  include_enrichment: boolean;
  include_lastfm_sync?: boolean;
  include_plex_sync?: boolean;
  include_projections_and_constellations: boolean;
  full_constellation_sweep?: boolean;
  include_lyrics_rag?: boolean;
  include_lyrics_llm?: boolean;
  current_phase_index: number;
  current_phase_id: string;
  overall_progress_pct: number;
  elapsed_seconds: number;
  eta_seconds?: number | null;
  speed_label: string;
  last_error?: string | null;
  phases: Record<string, PipelinePhaseInfo>;
  current_item?: PipelineCurrentItem | null;
  recent_tracks: Array<{
    file_name?: string;
    title?: string;
    artist?: string;
    format?: string;
    preset?: string;
    duration_sec?: number;
    bpm?: number;
    beat_stability?: number;
    beats_per_bar?: number;
    meter_complexity?: number;
    spectral_centroid_mean?: number;
    rms_energy_mean?: number;
    clap_temporal_variation?: number;
  }>;
  library_counts: {
    total_tracks: number;
    fast_count: number;
    deep_count: number;
    error_count: number;
    unanalyzed_count: number;
    audio_formats?: Record<string, number>;
    artwork_cached_total?: number;
    artwork_cached_found?: number;
    artwork_cached_none?: number;
    artwork_unique?: number;
  };
  lyrics_summary?: Partial<LyricsLibrarySummary>;
  has_lastfm_key: boolean;
  lastfm_username?: string;
  is_plex_configured?: boolean;
  plex_source_mode?: string;
}

export interface PipelineStartRequest {
  folder_path: string;
  preset: PresetType;
  include_enrichment: boolean;
  include_lastfm_sync?: boolean;
  include_plex_sync?: boolean;
  include_projections_and_constellations: boolean;
  full_constellation_sweep?: boolean;
  include_lyrics_rag?: boolean;
  include_lyrics_llm?: boolean;
  policy: ReanalysisPolicy;
  max_tracks?: number | null;
}

export interface PipelineEstimatePhase {
  id: string;
  label: string;
  enabled: boolean;
  items: number;
  unit?: string | null;
  rate?: number | null;
  seconds: number;
  source: string;
  samples: number;
  skipped_reason?: string | null;
  note?: string | null;
}

export interface PipelinePresetAudioEstimate {
  items: number;
  seconds: number;
  source: string;
}

export interface PipelineEstimateResponse {
  folder_path: string;
  preset: PresetType;
  policy: ReanalysisPolicy;
  phases: PipelineEstimatePhase[];
  total_seconds: number;
  range_low_seconds: number;
  range_high_seconds: number;
  confidence: "measured" | "partial" | "initial" | string;
  nothing_to_do: boolean;
  audio_by_preset: Record<string, PipelinePresetAudioEstimate>;
  note: string;
}


export interface ProvenanceMetadata {
  status?: string;
  last_lookup_at?: string;
  mbid?: string;
  musicbrainz_url?: string;
  effective?: {
    genre?: string;
    year?: number | null;
    source_used?: string;
  };
  provenance?: {
    local?: {
      genre?: string;
      year?: number | null;
      title?: string;
      artist?: string;
      album?: string;
    };
    neural_clap?: {
      top_descriptors?: string[];
      confidence?: number;
    };
    online_musicbrainz?: {
      status?: string;
      primary_genre?: string;
      genres?: string[];
      year?: number;
      mbid?: string;
      tags?: Array<{ name: string; count?: number; source?: string }>;
    };
    online_lastfm?: {
      status?: string;
      primary_genre?: string;
      genres?: string[];
      tags?: Array<{ name: string; weight?: number; source?: string }>;
    };
  };
  combined_tags?: Array<{
    name: string;
    source?: "local" | "musicbrainz" | "lastfm" | "neural_clap" | string;
    weight?: number;
    count?: number;
  }>;
}

// =============================================================================
// LABORATORIO ACÚSTICO / AUDIO-LLM (TASK-022)
// =============================================================================

export type AudioLabModelId =
  | "qwen2_audio"
  | "moss_music_instruct"
  | "moss_music_thinking"
  | "hybrid_dsp";

export type AudioLabPresetType =
  | "genre_breakdown"
  | "instrumentation"
  | "production_critique"
  | "vocal_analysis"
  | "json_tags"
  | "custom";

export interface AudioLabModelOption {
  id: string;
  name: string;
  description: string;
  vram_estimate_gb: number;
  specialty: string;
  is_experimental: boolean;
}

export interface AudioLabStatusResponse {
  status: "not_loaded" | "loading" | "loaded" | "error";
  current_model: string;
  device: string;
  device_name: string;
  is_cuda_available: boolean;
  vram_allocated_mb: number;
  vram_reserved_mb: number;
  vram_total_mb: number;
  vram_free_mb: number;
  status_message: string;
  available_models: AudioLabModelOption[];
}

export interface AudioLabQueryRequest {
  track_id: number;
  model_id?: string;
  preset?: AudioLabPresetType;
  custom_prompt?: string | null;
  start_sec?: number;
  duration_sec?: number;
  max_new_tokens?: number;
  temperature?: number;
  allow_simulation?: boolean;
}

export interface AudioLabQueryResponse {
  track_id: number;
  track_title: string;
  track_artist: string;
  model_used: string;
  preset_used: string;
  prompt_sent: string;
  analysis_text: string;
  parsed_json?: Record<string, any> | null;
  execution_time_sec: number;
  audio_slice_info: {
    orig_sr?: number;
    target_sr?: number;
    channels?: number;
    start_sec?: number;
    actual_duration_sec?: number;
    total_duration_sec?: number;
    num_samples_16k?: number;
    [key: string]: any;
  };
  metrics_context?: Record<string, any> | null;
  is_simulation?: boolean;
}

export interface AudioLabSaveTagsRequest {
  track_id: number;
  tags: string[];
  primary_genre?: string | null;
  subgenres?: string[] | null;
  critique_summary?: string | null;
  full_response?: string | null;
  model_id?: string;
}

export interface TrackSearchResultItem {
  id: number;
  title: string;
  artist: string;
  album: string;
  genre: string;
  format: string;
  duration_sec: number;
  has_tags: boolean;
}

// ---------------------------------------------------------------------------
// Tipos de Letras, Base de Datos Temática, LLM Local y Chatbot RAG
// ---------------------------------------------------------------------------

export interface CanonicalLyricThemeMeta {
  id: number;
  slug: string;
  name: string;
  description: string;
  color_hex: string;
}

export const CANONICAL_LYRIC_THEMES: CanonicalLyricThemeMeta[] = [
  { id: 1, slug: "love_romance", name: "Amor y Romance", color_hex: "#ff5c93", description: "Amor romántico, pasión, deseo, devoción, ternura y conexión afectiva." },
  { id: 2, slug: "heartbreak_loss", name: "Desamor y Ruptura", color_hex: "#6366f1", description: "Ruptura sentimental, tristeza amorosa, desengaño, nostalgia de pareja y soledad tras el adiós." },
  { id: 3, slug: "rebellion_protest", name: "Rebeldía y Crítica Social", color_hex: "#ef4444", description: "Protesta política, injusticia social, desafío al poder, anticapitalismo y resistencia colectiva." },
  { id: 4, slug: "party_hedonism", name: "Fiesta y Hedonismo", color_hex: "#f59e0b", description: "Baile, vida nocturna, club, celebración, seducción festiva y euforia colectiva." },
  { id: 5, slug: "introspection_identity", name: "Introspección e Identidad", color_hex: "#14b8a6", description: "Autoconocimiento, reflexión serena, madurez, paso del tiempo, memoria e identidad personal." },
  { id: 6, slug: "ambition_hustle", name: "Ambición y Superación", color_hex: "#eab308", description: "Éxito, esfuerzo, dinero, estatus, orgullo, resiliencia y triunfo frente a la adversidad." },
  { id: 7, slug: "nature_cosmos", name: "Naturaleza y Cosmos", color_hex: "#22c55e", description: "Paisajes naturales, mar, estaciones, lluvia, cielo, estrellas y contemplación del universo." },
  { id: 8, slug: "spirituality_faith", name: "Espiritualidad y Fe", color_hex: "#a855f7", description: "Trascendencia, religión, redención, alma, destino, oración y misticismo luminoso." },
  { id: 9, slug: "darkness_struggle", name: "Salud Mental y Trauma", color_hex: "#94a3b8", description: "Depresión, ansiedad, paranoia, trauma psicológico, vulnerabilidad psíquica, insomnio y desasosiego emocional." },
  { id: 10, slug: "friendship_youth", name: "Amistad y Juventud", color_hex: "#38bdf8", description: "Camaradería, verano, recuerdos juveniles, lealtad, hermandad y complicidad." },
  { id: 11, slug: "storytelling_ballad", name: "Narrativa y Crónica", color_hex: "#fb923c", description: "Relatos de personajes en tercera persona, crónicas cotidianas o folclóricas y escenas cinematográficas." },
  { id: 12, slug: "freedom_escape", name: "Libertad y Evasión", color_hex: "#ec4899", description: "Huida, viaje, carretera, romper ataduras, sueños y búsqueda de nuevos horizontes." },
  { id: 13, slug: "existential_nihilism", name: "Existencialismo y Nihilismo", color_hex: "#06b6d4", description: "Vacío de sentido, absurdo, alienación moderna, pesimismo filosófico, insignificancia cósmica y condición humana." },
  { id: 14, slug: "violence_war_rage", name: "Ira, Violencia y Guerra", color_hex: "#dc2626", description: "Furia, agresividad, brutalidad, campos de batalla, venganza, destrucción, odio y confrontación extrema." },
  { id: 15, slug: "death_grief_mortality", name: "Muerte, Duelo y Tragedia", color_hex: "#7c3aed", description: "Mortalidad, finitud, luto por seres queridos, enfermedad, despedida definitiva y tragedia vital." },
  { id: 16, slug: "addiction_self_destruction", name: "Adicciones y Autodestrucción", color_hex: "#84cc16", description: "Dependencia de drogas o alcohol, sobredosis, espiral autodestructiva, recaída y refugio en sustancias." },
  { id: 17, slug: "betrayal_toxic_relations", name: "Traición y Relaciones Tóxicas", color_hex: "#f43f5e", description: "Mentiras, manipulación, abuso emocional, hipocresía, rencor, falsos amigos y vínculos destructivos." },
  { id: 18, slug: "occult_scifi_mythology", name: "Ocultismo, Fantasía y Ciencia Ficción", color_hex: "#c026d3", description: "Demonios, rituales, terror, mitología épica, mundos distópicos, batallas cósmicas y ficción especulativa." },
  { id: 19, slug: "street_crime_survival", name: "Calle, Crimen y Supervivencia", color_hex: "#d97706", description: "Vida de barrio, marginalidad, delito, narcotráfico, códigos callejeros y supervivencia urbana." },
];

export interface ClusteredTopicRef {
  id: number;
  name: string;
  macro_theme_id?: number | null;
  confidence: number;
}

export interface TrackAlbumProfileRef {
  album_id: number;
  album_name: string;
  artist_name: string;
  year?: number | null;
  macro_theme_id?: number | null;
  macro_theme_name?: string | null;
  macro_theme_color?: string | null;
  secondary_macro_theme_id?: number | null;
  secondary_macro_theme_name?: string | null;
  sub_topics: string[];
  concept_summary: string;
  narrative_arc: string;
  emotional_progression: string;
  recurring_motifs: string[];
  dominant_tone: string;
  album_valence?: number | null;
  cohesion_score?: number | null;
  track_count: number;
  track_order: number;
  role_in_album: string;
}

export interface TrackLyricsDetailResponse {
  track_id: number;
  genre?: string;
  macro_genre_id?: number;
  macro_genre?: string;
  clean_subgenres?: string[];
  lyrics_status: string;
  source: string;
  language: string;
  is_synced: boolean;
  plain_lyrics: string;
  synced_lrc: string;
  lyric_line_count: number;
  fetched_at?: string | null;
  llm_status: string;
  llm_model: string;
  macro_theme_id?: number | null;
  macro_theme_name?: string | null;
  macro_theme_slug?: string | null;
  macro_theme_color?: string | null;
  sub_topics: string[];
  clustered_topics: ClusteredTopicRef[];
  summary: string;
  emotional_tone: string;
  lyric_valence?: number | null;
  poetic_density?: number | null;
  key_quote: string;
  llm_analyzed_at?: string | null;
  error_message: string;
  album_profile?: TrackAlbumProfileRef | null;
  embedded_in_file?: boolean | null;
  embed_warning?: string;
}

export interface LyricsLibrarySummary {
  total_completed_tracks: number;
  instrumental_tracks: number;
  lyrics_found: number;
  lyrics_synced: number;
  lyrics_not_found: number;
  lyrics_pending: number;
  lyrics_error: number;
  llm_analyzed: number;
  llm_pending: number;
  llm_error: number;
  total_topics: number;
  macro_themes_populated: number;
  albums_analyzed?: number;
  albums_eligible?: number;
  fts5_available: boolean;
  source_counts: Record<string, number>;
  language_counts: Record<string, number>;
}

export interface AlbumLyricsLLMStartRequest {
  limit?: number;
  backend?: "auto" | "ollama";
  model_name?: string | null;
  force?: boolean;
  artist?: string | null;
  album?: string | null;
}

export interface AlbumLyricsLLMStatusResponse {
  is_running: boolean;
  is_paused: boolean;
  phase: string;
  active_backend: string;
  active_model: string;
  total: number;
  processed: number;
  analyzed: number;
  errors: number;
  current_album: string;
  message: string;
  started_at?: string | null;
  finished_at?: string | null;
  elapsed_seconds?: number;
  eta_seconds?: number | null;
  avg_query_seconds?: number | null;
  overall_avg_query_seconds?: number | null;
  queries_completed?: number;
  vram_telemetry: Record<string, unknown>;
}

export interface AlbumStoryActItem {
  act_title: string;
  track_range: string;
  summary: string;
}

export interface AlbumLinkedTrackItem {
  track_id: number;
  title: string;
  artist: string;
  track_order: number;
  role_in_album: string;
  duration_sec?: number;
  user_play_count?: number;
  user_rating?: number;
  macro_theme_id?: number | null;
  macro_theme_name?: string | null;
  macro_theme_color?: string | null;
  track_summary?: string;
  key_quote?: string;
  emotional_tone?: string;
  is_synced?: boolean;
  lyrics_source?: string;
  language?: string;
}

export interface LyricAlbumProfileItem {
  id: number;
  artist_name: string;
  album_name: string;
  year?: number | null;
  genre: string;
  macro_genre_id?: number;
  macro_genre?: string;
  clean_subgenres?: string[];
  llm_status: string;
  llm_model: string;
  macro_theme_id?: number | null;
  macro_theme_name?: string | null;
  macro_theme_color?: string | null;
  secondary_macro_theme_id?: number | null;
  secondary_macro_theme_name?: string | null;
  sub_topics: string[];
  concept_summary: string;
  narrative_arc: string;
  narrative_type?: "story_concept" | "thematic_cycle" | "collection" | string;
  full_story?: string;
  story_acts?: AlbumStoryActItem[];
  emotional_progression: string;
  recurring_motifs: string[];
  dominant_tone: string;
  album_valence?: number | null;
  cohesion_score?: number | null;
  track_count: number;
  total_scrobbles?: number;
  played_tracks_count?: number;
  listen_coverage_pct?: number;
  avg_rating?: number | null;
  rated_tracks_count?: number;
  last_played_at?: string | null;
  file_added_at?: string | null;
  llm_analyzed_at?: string | null;
  tracks: AlbumLinkedTrackItem[];
}

export type SortDirection = "asc" | "desc";

export type LyricsTrackSortBy =
  | "plays"
  | "rating"
  | "macro_theme"
  | "sub_topic"
  | "last_played"
  | "file_added"
  | "valence"
  | "poetic_density"
  | "bpm"
  | "year"
  | "duration"
  | "artist"
  | "title";

export type LyricsAlbumSortBy =
  | "plays"
  | "rating"
  | "macro_theme"
  | "sub_topic"
  | "cohesion"
  | "valence"
  | "listen_coverage"
  | "last_played"
  | "file_added"
  | "track_count"
  | "year"
  | "artist"
  | "title";

export interface LyricAlbumsListResponse {
  total: number;
  items: LyricAlbumProfileItem[];
}

export interface LyricsCaptureStartRequest {
  limit?: number;
  use_lrclib?: boolean;
  include_not_found?: boolean;
  include_instrumental?: boolean;
  force?: boolean;
  track_ids?: number[];
  chain_llm?: boolean;
  llm_backend?: "auto" | "ollama";
  llm_model_name?: string | null;
  llm_force?: boolean;
  auto_cluster_topics?: boolean;
  include_albums?: boolean;
  album_limit?: number;
  use_album_context?: boolean;
}

export interface LyricsCaptureStatusResponse {
  is_running: boolean;
  is_paused: boolean;
  phase: string;
  total: number;
  processed: number;
  found: number;
  synced: number;
  instrumental_skipped: number;
  not_found: number;
  errors: number;
  current_track: string;
  message: string;
  started_at?: string | null;
  finished_at?: string | null;
  elapsed_seconds?: number;
  eta_seconds?: number | null;
  avg_query_seconds?: number | null;
  queries_completed?: number;
}

export interface LyricsLLMStartRequest {
  limit?: number;
  backend?: "auto" | "ollama";
  model_name?: string | null;
  force?: boolean;
  auto_cluster_topics?: boolean;
  track_ids?: number[];
  include_albums?: boolean;
  album_limit?: number;
}

export interface LyricsLLMStatusResponse {
  is_running: boolean;
  is_paused: boolean;
  phase: string;
  active_backend: string;
  active_model: string;
  total: number;
  processed: number;
  analyzed: number;
  errors: number;
  queued_tracks?: number;
  current_track: string;
  message: string;
  started_at?: string | null;
  finished_at?: string | null;
  elapsed_seconds?: number;
  eta_seconds?: number | null;
  avg_query_seconds?: number | null;
  overall_avg_query_seconds?: number | null;
  queries_completed?: number;
  vram_telemetry: Record<string, unknown>;
}

export interface AlbumReprocessTracksResponse {
  album_id: number;
  album_name: string;
  artist_name: string;
  queued_count: number;
  already_queued_count: number;
  skipped_no_lyrics: number;
  appended_to_running: boolean;
  reanalyze_album?: boolean;
  llm_status: LyricsLLMStatusResponse;
}

export interface LyricsMacroTopicRef {
  id: number;
  name: string;
  track_count: number;
}

export interface LyricsMacroQuoteSample {
  text: string;
  artist: string;
  title: string;
}

export interface LyricsMacroThemeStat {
  id: number;
  slug: string;
  name: string;
  description: string;
  color_hex: string;
  track_count: number;
  avg_valence: number;
  avg_poetic_density: number;
  top_topics: string[];
  top_topic_items?: LyricsMacroTopicRef[];
  top_artists?: string[];
  artwork_track_ids?: number[];
  sample_quote?: LyricsMacroQuoteSample | null;
  sample_quotes?: LyricsMacroQuoteSample[];
}

export interface LyricsTopicClusterItem {
  id: number;
  name: string;
  macro_theme_id?: number | null;
  macro_theme_name?: string | null;
  macro_theme_color?: string | null;
  description: string;
  keywords: string[];
  track_count: number;
}

export interface LyricsDatabaseTrackItem {
  id: number;
  title: string;
  artist: string;
  album: string;
  genre: string;
  macro_genre_id?: number;
  macro_genre?: string;
  clean_subgenres?: string[];
  year?: number | null;
  bpm: number;
  camelot_code: string;
  duration_sec: number;
  user_play_count?: number;
  user_rating?: number;
  last_played_at?: string | null;
  file_added_at?: string | null;
  lyrics_status: string;
  source: string;
  language: string;
  is_synced: boolean;
  llm_status: string;
  macro_theme_id?: number | null;
  macro_theme_name?: string | null;
  macro_theme_color?: string | null;
  sub_topics: string[];
  summary: string;
  emotional_tone: string;
  lyric_valence?: number | null;
  poetic_density?: number | null;
  key_quote: string;
  lyrics_excerpt: string;
}

export interface LyricsDatabaseOverviewResponse {
  summary: LyricsLibrarySummary;
  macro_themes: LyricsMacroThemeStat[];
  topics: LyricsTopicClusterItem[];
}

export interface LyricsDatabaseSearchResponse {
  total: number;
  items: LyricsDatabaseTrackItem[];
}

export interface LyricsChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface LyricsChatRequest {
  query: string;
  history?: LyricsChatMessage[];
  backend?: string;
  model_name?: string | null;
  top_k?: number;
  macro_theme_id?: number | null;
  topic_id?: number | null;
  session_id?: string | null;
  persist_session?: boolean;
  active_galaxy_track_ids?: number[] | null;
}

export interface LyricsChatMatchedTrack {
  id: number;
  title: string;
  artist: string;
  album: string;
  genre: string;
  macro_genre_id?: number;
  macro_genre?: string;
  clean_subgenres?: string[];
  year?: number | null;
  bpm: number;
  camelot_code: string;
  macro_theme_id?: number | null;
  macro_theme_name?: string | null;
  macro_theme_color?: string | null;
  sub_topics: string[];
  summary: string;
  emotional_tone?: string;
  key_quote: string;
  lyric_valence?: number | null;
  poetic_density?: number | null;
  user_play_count?: number;
  user_rating?: number;
  file_added_at?: string | null;
  last_played_at?: string | null;
  is_live?: boolean;
  score: number;
}

export interface LyricsChatResponse {
  answer: string;
  matched_tracks: LyricsChatMatchedTrack[];
  matched_track_ids: number[];
  detected_filters: Record<string, unknown>;
  retrieval_steps?: string[];
  used_backend: string;
  used_model: string;
  latency_ms: number;
  truncated?: boolean;
  session_id?: string | null;
  session_title?: string | null;
}

export interface ChatSessionSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  pinned: boolean;
  turn_count: number;
  last_model: string;
}

export interface ChatSessionListResponse {
  sessions: ChatSessionSummary[];
}

export interface ChatMessageRecord {
  id: string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  query_text?: string;
  matched_tracks: LyricsChatMatchedTrack[];
  matched_track_ids: number[];
  detected_filters: Record<string, unknown>;
  retrieval_steps: string[];
  reasoning?: string;
  used_backend?: string;
  used_model?: string;
  latency_ms?: number;
  truncated?: boolean;
  created_at: string;
}

export interface ChatSessionDetailResponse extends ChatSessionSummary {
  messages: ChatMessageRecord[];
}

export interface ChatSessionPruneResponse {
  deleted_count: number;
  older_than_days: number;
}

export interface LyricsInitialSuggestionsResponse {
  questions: string[];
  total_corpus: number;
}

export interface LyricsChatFollowupRequest {
  query: string;
  answer: string;
  matched_tracks: LyricsChatMatchedTrack[];
  detected_filters?: Record<string, unknown>;
  retrieval_steps?: string[];
  previous_questions?: string[];
  previous_suggestions?: string[];
  backend?: string;
  model_name?: string | null;
}

export interface LyricsChatFollowupResponse {
  questions: string[];
  used_backend: string;
  used_model: string;
  latency_ms: number;
}

export interface LyricsSettingsResponse {
  llm_backend: "auto" | "ollama";
  ollama_base_url: string;
  ollama_model: string;
  context_window?: number;
  has_llm_api_key?: boolean;
  llm_api_key_masked?: string;
  has_genius_token?: boolean;
  genius_token_masked?: string;
  ollama_reachable: boolean;
  ollama_available_models: string[];
  vram_telemetry: Record<string, unknown>;
  backend_hostname?: string;
  backend_host_ip?: string;
  extra_llm_endpoints?: Array<{ label: string; url: string }>;
}

export interface LyricsSettingsUpdateRequest {
  llm_backend?: "auto" | "ollama";
  ollama_base_url?: string;
  ollama_model?: string;
  context_window?: number;
  llm_api_key?: string | null;
  genius_access_token?: string | null;
}

export interface GeniusLookupResponse {
  track_id: number;
  has_token: boolean;
  matched: boolean;
  genius_song_id?: number | null;
  genius_title: string;
  genius_artist: string;
  genius_url: string;
  search_url: string;
  lyrics_state: string;
  message: string;
}

export interface ManualLyricsUpdateRequest {
  lyrics_text: string;
  clean_genius_noise?: boolean;
  language?: string | null;
  save_sidecar?: boolean;
  embed_in_file?: boolean;
  mark_instrumental?: boolean;
}

export interface ArtworkCacheSummary {
  total_tracks: number;
  cached_total: number;
  cached_found: number;
  cached_none: number;
  pending_tracks: number;
  unique_artworks: number;
  disk_bytes: number;
  sm_max_px: number;
  md_max_px: number;
}

export interface ArtworkPrecacheStartRequest {
  force_refresh?: boolean;
  workers?: number;
}

export interface ArtworkPrecacheStatusResponse {
  state: string;
  is_running: boolean;
  is_paused: boolean;
  force_refresh: boolean;
  total_targets: number;
  processed: number;
  found: number;
  missing_art: number;
  unavailable: number;
  errors: number;
  progress_pct: number;
  items_per_sec: number;
  eta_seconds?: number | null;
  current_track: string;
  started_at?: string | null;
  finished_at?: string | null;
  last_error?: string | null;
  summary: ArtworkCacheSummary;
}

// --- Descubrimiento & Recomendaciones Híbridas (Last.fm + MERT/CLAP + Previews) ---

export type RecommendationScope = "local" | "external";
export type RecommendationCategory = "all" | "artists" | "albums" | "tracks" | "forgotten";
export type RecommendationSeedWindow = "30d" | "90d" | "180d" | "365d" | "all" | "plex_favorites";

export interface RecommendationGraphSummary {
  seed_artists_cached: number;
  similar_artist_links: number;
  similar_track_links: number;
  top_releases_cached: number;
  top_tracks_cached: number;
  station_tracks_cached: number;
  last_graph_sync_at?: string | null;
}

export interface RecommendationGraphSyncStartRequest {
  seed_window?: RecommendationSeedWindow;
  max_seed_artists?: number;
  max_seed_tracks?: number;
  include_station?: boolean;
  force_refresh?: boolean;
}

export interface RecommendationGraphSyncStatusResponse {
  state: string;
  is_running: boolean;
  is_paused: boolean;
  phase: string;
  processed: number;
  total: number;
  progress_pct: number;
  similar_artists_saved: number;
  similar_tracks_saved: number;
  top_releases_saved: number;
  top_tracks_saved: number;
  station_tracks_saved: number;
  current_item: string;
  elapsed_seconds: number;
  avg_query_seconds?: number | null;
  eta_seconds?: number | null;
  last_error?: string | null;
  has_api_key: boolean;
  username: string;
  graph_summary: RecommendationGraphSummary;
}

export interface RecommendationCardItem {
  entity_key: string;
  scope: RecommendationScope;
  entity_type: "artist" | "album" | "track";
  badge_kind: string;
  artist: string;
  title: string;
  album: string;
  genre: string;
  macro_genre_id?: number;
  macro_genre?: string;
  clean_subgenres?: string[];
  year?: number | null;
  duration_sec: number;
  score: number;
  social_score: number;
  acoustic_score: number;
  reason_primary: string;
  reason_secondary: string;
  similar_to: string[];
  artwork_track_id?: number | null;
  cover_url: string;
  preview_url: string;
  representative_track_id?: number | null;
  track_ids: number[];
  total_tracks: number;
  unheard_tracks: number;
  user_play_count: number;
  plex_view_count: number;
  user_rating: number;
  last_played_at?: string | null;
  wishlist_status?: string | null;
  external_links: Record<string, string>;
}

export interface RecommendationListResponse {
  scope: RecommendationScope;
  category: string;
  seed_window: string;
  graph_synced: boolean;
  latency_ms: number;
  counts_by_category: Record<string, number>;
  library_kpis: {
    total_tracks?: number;
    unheard_tracks?: number;
    unheard_albums?: number;
    unheard_artists?: number;
    wishlist_pending?: number;
    wishlist_acquired?: number;
    seed_artists_cached?: number;
    similar_artist_links?: number;
    similar_track_links?: number;
    top_releases_cached?: number;
    top_tracks_cached?: number;
    station_tracks_cached?: number;
    last_graph_sync_at?: string | null;
  };
  items: RecommendationCardItem[];
}

export interface RecommendationEntityTrackItem {
  track_number: number;
  disc_number: number;
  title: string;
  artist: string;
  album: string;
  duration_sec: number;
  local_track_id?: number | null;
  user_play_count: number;
  plex_view_count: number;
  user_rating: number;
  preview_url: string;
}

export interface RecommendationEntityDetailResponse {
  scope: RecommendationScope;
  entity_type: string;
  artist: string;
  album: string;
  year?: number | null;
  artwork_track_id?: number | null;
  cover_url: string;
  preview_url: string;
  source: string;
  external_links: Record<string, string>;
  tracks: RecommendationEntityTrackItem[];
}

export interface ExternalPreviewResolveRequest {
  entity_type: "track" | "album" | "artist";
  artist: string;
  title?: string;
  album?: string;
  force_refresh?: boolean;
}

export interface ExternalPreviewResolveResponse {
  cache_key: string;
  entity_type: string;
  artist: string;
  title: string;
  album: string;
  preview_url: string;
  cover_url: string;
  duration_sec: number;
  release_year?: number | null;
  source: string;
  tracklist: Array<Record<string, unknown>>;
  external_links: Record<string, string>;
  cached: boolean;
}

export interface RecommendationFeedbackRequest {
  entity_type: "track" | "album" | "artist";
  status: "wishlist" | "acquired" | "dismissed" | "snoozed" | "clear";
  artist: string;
  title?: string;
  album?: string;
  entity_key?: string;
  cover_url?: string;
  local_track_id?: number | null;
  notes?: string;
  reason_summary?: string;
  snooze_days?: number;
}

export interface RecommendationWishlistItem {
  entity_key: string;
  entity_type: "track" | "album" | "artist";
  status: string;
  artist: string;
  title: string;
  album: string;
  cover_url: string;
  artwork_track_id?: number | null;
  local_track_id?: number | null;
  track_ids: number[];
  notes: string;
  reason_summary: string;
  external_links: Record<string, string>;
  created_at: string;
  updated_at: string;
}

export interface RecommendationWishlistResponse {
  newly_reconciled: number;
  wishlist_count: number;
  acquired_count: number;
  dismissed_count: number;
  items: RecommendationWishlistItem[];
}

export type NewReleasesTabMode = "out_now" | "coming_soon";
export type NewReleasesSourceFilter = "all" | "scrobbled" | "similar";
export type NewReleasesRecordTypes = "all" | "albums_eps" | "albums" | "singles";
export type NewReleasesSortBy = "release_date" | "affinity";

export interface NewReleasesSyncStartRequest {
  seed_window?: RecommendationSeedWindow;
  max_artists?: number;
  force_refresh?: boolean;
}

export interface NewReleasesSyncStatusResponse {
  state: string;
  is_running: boolean;
  processed: number;
  total: number;
  progress_pct: number;
  releases_saved: number;
  upcoming_saved: number;
  current_artist: string;
  elapsed_seconds: number;
  last_error?: string | null;
  artists_checked: number;
  out_now_cached: number;
  upcoming_cached: number;
  last_sync_at?: string | null;
}

export interface NewReleaseItem {
  entity_key: string;
  scope: RecommendationScope;
  entity_type: "album" | "track";
  record_type: "album" | "ep" | "single";
  release_status: NewReleasesTabMode;
  origin: "scrobbled" | "similar";
  artist: string;
  title: string;
  album: string;
  release_date: string;
  days_from_today: number;
  track_count: number;
  score: number;
  reason_primary: string;
  reason_secondary: string;
  similar_to: string[];
  in_library: boolean;
  artwork_track_id?: number | null;
  representative_track_id?: number | null;
  track_ids: number[];
  user_play_count: number;
  user_rating: number;
  cover_url: string;
  preview_url: string;
  wishlist_status?: string | null;
  external_links: Record<string, string>;
}

export interface NewReleasesListResponse {
  release_tab: NewReleasesTabMode;
  source_filter: NewReleasesSourceFilter;
  record_types: NewReleasesRecordTypes;
  recency_days: number;
  sort_by: NewReleasesSortBy;
  seed_window: string;
  latency_ms: number;
  out_now_count: number;
  coming_soon_count: number;
  candidate_artists_count: number;
  sync_status: NewReleasesSyncStatusResponse;
  items: NewReleaseItem[];
  coming_soon_preview: NewReleaseItem[];
}

export interface GenreTaxonomyDistributionItem {
  id: number;
  slug: string;
  name: string;
  color_hex: string;
  description: string;
  track_count: number;
  album_count: number;
  top_subgenres: string[];
}

export interface GenreTaxonomySummaryResponse {
  total_tracks: number;
  classified_tracks: number;
  pending_tracks: number;
  total_albums: number;
  classified_albums: number;
  pending_albums: number;
  raw_distinct_genres: number;
  clean_distinct_subgenres: number;
  last_analyzed_at?: string | null;
  distribution: GenreTaxonomyDistributionItem[];
}

export interface GenreTaxonomyStartRequest {
  force?: boolean;
  max_albums?: number | null;
  model?: string | null;
  base_url?: string | null;
  concurrency?: number;
}

export interface GenreTaxonomyStatusResponse {
  state: string;
  is_running: boolean;
  is_paused: boolean;
  processed_albums: number;
  total_albums: number;
  classified_tracks: number;
  failed_albums: number;
  progress_pct: number;
  current_album: string;
  model_used: string;
  elapsed_seconds: number;
  avg_query_seconds?: number | null;
  eta_seconds?: number | null;
  last_error?: string | null;
  llm_reachable: boolean;
  llm_base_url?: string;
  available_models: string[];
  summary?: GenreTaxonomySummaryResponse | null;
}

export interface DiscoverAdvisorExplainRequest {
  entity_key: string;
  scope: RecommendationScope;
  entity_type: "artist" | "album" | "track";
  badge_kind?: string;
  artist: string;
  title?: string;
  album?: string;
  genre?: string;
  clean_subgenres?: string[];
  macro_genre?: string;
  macro_genre_id?: number;
  year?: number | null;
  score?: number;
  social_score?: number;
  acoustic_score?: number;
  reason_primary?: string;
  reason_secondary?: string;
  similar_to?: string[];
  representative_track_id?: number | null;
  track_ids?: number[];
  user_play_count?: number;
  plex_view_count?: number;
  user_rating?: number;
  last_played_at?: string | null;
  seed_window?: RecommendationSeedWindow;
  model?: string | null;
  force_refresh?: boolean;
}

export interface DiscoverAdvisorExplainResponse {
  entity_key: string;
  headline: string;
  explanation: string;
  listening_tip: string;
  connection_points: string[];
  model_used: string;
  latency_ms: number;
  cached: boolean;
}

export interface DiscoverAdvisorBriefingCandidate {
  entity_key: string;
  entity_type: "artist" | "album" | "track";
  badge_kind?: string;
  artist: string;
  title?: string;
  album?: string;
  genre?: string;
  score?: number;
  reason_primary?: string;
  similar_to?: string[];
  unheard_tracks?: number;
  user_play_count?: number;
  user_rating?: number;
}

export interface DiscoverAdvisorBriefingRequest {
  scope: RecommendationScope;
  category: RecommendationCategory;
  seed_window: RecommendationSeedWindow;
  items: DiscoverAdvisorBriefingCandidate[];
  model?: string | null;
  force_refresh?: boolean;
}

export interface DiscoverAdvisorPickItem {
  entity_key: string;
  label: string;
  pitch: string;
}

export interface DiscoverAdvisorBriefingResponse {
  title: string;
  taste_pulse: string;
  top_picks: DiscoverAdvisorPickItem[];
  forgotten_spotlight?: DiscoverAdvisorPickItem | null;
  model_used: string;
  latency_ms: number;
  cached: boolean;
}

// ---------------------------------------------------------------------------
// Pestaña Experimentos: Puente Sonoro (Transición A -> B)
// ---------------------------------------------------------------------------

export type TransitionModeType = "hybrid" | "neural" | "dj_flow" | "lyrical_mood";

export interface ExperimentTrackPickerItem {
  id: number;
  title: string;
  artist: string;
  album: string;
  genre: string;
  macro_genre: string;
  year: number | null;
  duration_sec: number;
  bpm: number;
  camelot_code: string;
  has_mert: boolean;
  has_clap: boolean;
  has_lyrics: boolean;
}

export interface TrackTransitionRequest {
  start_track_id: number;
  end_track_id: number;
  steps?: number;
  mode?: TransitionModeType;
  avoid_same_artist?: boolean;
  excluded_track_ids?: number[];
}

export interface TransitionStepDiagnostics {
  overall_coherence: number;
  acoustic_sim: number;
  bpm_delta: number | null;
  camelot_relation: string;
  lyric_sim: number | null;
  bridge_note: string;
}

export interface TransitionTrackStepItem {
  track_id: number;
  position_index: number;
  role: "start" | "bridge" | "end";
  progress_pct: number;
  title: string;
  artist: string;
  album: string;
  genre: string;
  macro_genre: string;
  year: number | null;
  duration_sec: number;
  bpm: number;
  camelot_code: string;
  musical_key: string;
  energy: number;
  brightness: number;
  lufs: number | null;
  lyric_valence: number | null;
  macro_theme: string;
  user_play_count: number;
  user_rating: number;
  step_from_prev: TransitionStepDiagnostics | null;
}

export interface TrackTransitionResponse {
  start_track_id: number;
  end_track_id: number;
  requested_steps: number;
  actual_steps: number;
  mode: TransitionModeType;
  avoid_same_artist: boolean;
  direct_similarity: number;
  mean_step_coherence: number;
  min_step_coherence: number;
  total_duration_sec: number;
  modalities_used: string[];
  execution_time_ms: number;
  items: TransitionTrackStepItem[];
}

export interface ExperimentDissimilarTrackResponse {
  track: ExperimentTrackPickerItem;
  similarity: number;
  mode: TransitionModeType;
  modalities_used: string[];
}

export type SystemMetricsIntervalSec = 1 | 3 | 5;

export interface SystemMetricsResponse {
  hostname: string;
  timestamp: number;
  cpu_pct: number;
  cpu_cores: number | null;
  ram_free_gb: number;
  ram_total_gb: number;
  ram_used_pct: number;
  gpu_available: boolean;
  gpu_name: string | null;
  gpu_util_pct: number | null;
  vram_free_gb: number | null;
  vram_total_gb: number | null;
  vram_used_pct: number | null;
  gpu_temp_c: number | null;
}

export type SystemMetricsMemUnit = "gb" | "pct";
export type SystemMetricsPctMode = "used" | "free";
export type StartupTabPolicy = "last" | "lyrics" | "discover" | "visualizer" | "analysis";
export type DiscoverDefaultView = "local" | "external" | "new_releases" | "wishlist";
export type VisualizerColorLensDefault =
  | "constellations"
  | "fourth_dimension"
  | "macro_genre"
  | "lyric_theme"
  | "listening_heatmap";
export type SettingsSectionId =
  | "all"
  | "interface"
  | "ai_llm"
  | "integrations"
  | "module_defaults";




export interface DuplicateScanRequest {
  space?: "clap" | "mert" | "hybrid";
  min_similarity?: number;
  max_groups?: number;
  same_artist_only?: boolean;
  category_filter?: string | null;
}

export interface DuplicateTrackMember {
  id: number;
  title: string;
  artist: string;
  album: string;
  genre: string;
  format: string;
  bitrate_kbps?: number | null;
  sample_rate?: number | null;
  bit_depth?: number | null;
  file_size_bytes: number;
  duration_sec: number;
  is_live: boolean;
  user_rating: number;
  user_play_count: number;
  similarity: number;
  is_keeper: boolean;
}

export interface DuplicateTrackGroup {
  group_id: string;
  relationship_type: string;
  max_similarity: number;
  recommended_keeper_id: number;
  reclaimable_bytes: number;
  members: DuplicateTrackMember[];
}

export interface DuplicateScanResponse {
  space: string;
  min_similarity: number;
  scanned_tracks: number;
  total_groups: number;
  reclaimable_bytes: number;
  category_counts: Record<string, number>;
  execution_time_ms: number;
  groups: DuplicateTrackGroup[];
}
