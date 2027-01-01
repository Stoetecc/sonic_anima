import {
  AnalysisProgressResponse,
  ArtworkPrecacheStartRequest,
  ArtworkPrecacheStatusResponse,
  AudioLabQueryRequest,
  AudioLabQueryResponse,
  AudioLabSaveTagsRequest,
  AudioLabStatusResponse,
  AudioWaveformResponse,
  ChatSessionDetailResponse,
  ChatSessionListResponse,
  ChatSessionPruneResponse,
  ChatSessionSummary,
  ConstellationRequest,
  ConstellationResponse,
  ConstellationSweepRequest,
  ConstellationSweepStatusResponse,
  EnrichmentProgressResponse,
  EnrichmentStartRequest,
  FeatureSpaceType,
  LastFmSettingsResponse,
  LastFmSyncMode,
  LastFmSyncStatusResponse,
  PipelineEstimateResponse,
  PipelineStartRequest,
  PipelineStatusResponse,
  PlexSettingsResponse,
  PlexSourceMode,
  PlexSyncStatusResponse,
  PlexTestResponse,
  PrecomputeStatusResponse,
  PresetType,
  ProjectionRequest,
  ProjectionResponse,
  ReanalysisPolicy,
  ScalingType,
  StartPrecomputeRequest,
  TrackDetailResponse,
  TrackLyricsDetailResponse,
  TrackRatingUpdateResponse,
  TrackSearchResultItem,
  TrackSimilarityResponse,
  TrazaFeaturesPushResponse,
  TrazaSettingsResponse,
  TrazaTestResponse,
  LyricsLibrarySummary,
  LyricsCaptureStartRequest,
  LyricsCaptureStatusResponse,
  LyricsLLMStartRequest,
  LyricsLLMStatusResponse,
  LyricsDatabaseOverviewResponse,
  LyricsDatabaseSearchResponse,
  LyricsChatFollowupRequest,
  LyricsChatFollowupResponse,
  LyricsChatRequest,
  LyricsChatResponse,
  LyricsInitialSuggestionsResponse,
  LyricsSettingsResponse,
  LyricsSettingsUpdateRequest,
  GeniusLookupResponse,
  ManualLyricsUpdateRequest,
  AlbumLyricsLLMStartRequest,
  AlbumLyricsLLMStatusResponse,
  AlbumReprocessTracksResponse,
  ExternalPreviewResolveRequest,
  ExternalPreviewResolveResponse,
  LyricAlbumProfileItem,
  LyricAlbumsListResponse,
  LyricsTrackSortBy,
  LyricsAlbumSortBy,
  RecommendationCategory,
  RecommendationEntityDetailResponse,
  RecommendationFeedbackRequest,
  RecommendationGraphSyncStartRequest,
  RecommendationGraphSyncStatusResponse,
  RecommendationListResponse,
  RecommendationScope,
  RecommendationSeedWindow,
  RecommendationWishlistResponse,
  NewReleasesListResponse,
  GenreTaxonomyStartRequest,
  GenreTaxonomyStatusResponse,
  GenreTaxonomySummaryResponse,
  DiscoverAdvisorBriefingRequest,
  DiscoverAdvisorBriefingResponse,
  DiscoverAdvisorExplainRequest,
  DiscoverAdvisorExplainResponse,
  DuplicateScanRequest,
  DuplicateScanResponse,
  NewReleasesRecordTypes,
  NewReleasesSortBy,
  NewReleasesSourceFilter,
  NewReleasesSyncStartRequest,
  NewReleasesSyncStatusResponse,
  NewReleasesTabMode,
  SortDirection,
  ExperimentDissimilarTrackResponse,
  ExperimentTrackPickerItem,
  SystemMetricsResponse,
  TrackTransitionRequest,
  TrackTransitionResponse,
} from "../types";

const API_BASE = "/api";

async function extractHttpErrorMessage(res: Response): Promise<string> {
  let rawText = "";
  try {
    rawText = await res.text();
  } catch {
    rawText = "";
  }
  const statusFallback = res.statusText
    ? `HTTP ${res.status} ${res.statusText}`
    : `HTTP ${res.status}`;
  const trimmed = rawText.trim();
  if (!trimmed) {
    return statusFallback;
  }
  try {
    const data = JSON.parse(trimmed);
    if (data && typeof data === "object" && "detail" in data && data.detail !== undefined && data.detail !== null) {
      if (Array.isArray(data.detail)) {
        const msgs = data.detail
          .map((item: unknown) =>
            item && typeof item === "object" && "msg" in item
              ? String((item as { msg: unknown }).msg)
              : JSON.stringify(item)
          )
          .filter(Boolean);
        if (msgs.length > 0) return msgs.join("; ");
      }
      return typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    }
    if (data !== null && data !== undefined) {
      return typeof data === "string" ? data : JSON.stringify(data);
    }
  } catch {
    // Respuesta no JSON (p. ej. texto plano de Starlette o HTML de proxy)
  }
  if (trimmed.startsWith("<")) {
    return statusFallback;
  }
  return `${statusFallback}: ${trimmed.slice(0, 300)}`;
}

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    throw new Error(await extractHttpErrorMessage(res));
  }
  return res.json() as Promise<T>;
}

export const apiClient = {
  async fetchProjection(req: ProjectionRequest): Promise<ProjectionResponse> {
    const res = await fetch(`${API_BASE}/projection`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<ProjectionResponse>(res);
  },

  async fetchConstellations(req: ConstellationRequest): Promise<ConstellationResponse> {
    const res = await fetch(`${API_BASE}/constellations`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<ConstellationResponse>(res);
  },

  async startConstellationSweep(req?: ConstellationSweepRequest): Promise<ConstellationSweepStatusResponse> {
    const res = await fetch(`${API_BASE}/constellations/sweep/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req || {}),
    });
    return handleJson<ConstellationSweepStatusResponse>(res);
  },

  async fetchConstellationSweepStatus(params?: {
    algorithm?: string;
    dimensions?: number;
    scaling?: string;
    feature_space?: string;
  }): Promise<ConstellationSweepStatusResponse> {
    const q = new URLSearchParams();
    if (params?.algorithm) q.set("algorithm", params.algorithm);
    if (params?.dimensions) q.set("dimensions", String(params.dimensions));
    if (params?.scaling) q.set("scaling", params.scaling);
    if (params?.feature_space) q.set("feature_space", params.feature_space);
    const res = await fetch(`${API_BASE}/constellations/sweep/status?${q.toString()}`);
    return handleJson<ConstellationSweepStatusResponse>(res);
  },

  async cancelConstellationSweep(): Promise<ConstellationSweepStatusResponse> {
    const res = await fetch(`${API_BASE}/constellations/sweep/cancel`, { method: "POST" });
    return handleJson<ConstellationSweepStatusResponse>(res);
  },

  async fetchTrackDetail(trackId: number, isDemo: boolean): Promise<TrackDetailResponse> {
    const res = await fetch(`${API_BASE}/tracks/${trackId}?is_demo=${isDemo}`);
    return handleJson<TrackDetailResponse>(res);
  },

  async fetchTrackWaveform(
    trackId: number,
    isDemo: boolean,
    points: number = 96
  ): Promise<AudioWaveformResponse> {
    const params = new URLSearchParams({
      is_demo: String(isDemo),
      points: String(points),
    });
    const res = await fetch(`${API_BASE}/audio/${trackId}/waveform?${params.toString()}`);
    return handleJson<AudioWaveformResponse>(res);
  },

  getTrackStreamUrl(trackId: number, isDemo: boolean = false): string {
    return `${API_BASE}/audio/${trackId}/stream?is_demo=${isDemo}`;
  },

  getTrackArtworkUrl(
    trackId: number,
    size: "sm" | "md" = "sm",
    isDemo: boolean = false
  ): string {
    return `${API_BASE}/audio/${trackId}/artwork?size=${size}&is_demo=${isDemo}`;
  },

  async fetchArtworkPrecacheStatus(): Promise<ArtworkPrecacheStatusResponse> {
    const res = await fetch(`${API_BASE}/artwork/precache/status`);
    return handleJson<ArtworkPrecacheStatusResponse>(res);
  },

  async startArtworkPrecache(
    req?: ArtworkPrecacheStartRequest
  ): Promise<ArtworkPrecacheStatusResponse> {
    const res = await fetch(`${API_BASE}/artwork/precache/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req || {}),
    });
    return handleJson<ArtworkPrecacheStatusResponse>(res);
  },

  async pauseArtworkPrecache(): Promise<ArtworkPrecacheStatusResponse> {
    const res = await fetch(`${API_BASE}/artwork/precache/pause`, { method: "POST" });
    return handleJson<ArtworkPrecacheStatusResponse>(res);
  },

  async resumeArtworkPrecache(): Promise<ArtworkPrecacheStatusResponse> {
    const res = await fetch(`${API_BASE}/artwork/precache/resume`, { method: "POST" });
    return handleJson<ArtworkPrecacheStatusResponse>(res);
  },

  async stopArtworkPrecache(): Promise<ArtworkPrecacheStatusResponse> {
    const res = await fetch(`${API_BASE}/artwork/precache/stop`, { method: "POST" });
    return handleJson<ArtworkPrecacheStatusResponse>(res);
  },

  async clearArtworkCache(): Promise<ArtworkPrecacheStatusResponse> {
    const res = await fetch(`${API_BASE}/artwork/cache/clear`, { method: "POST" });
    return handleJson<ArtworkPrecacheStatusResponse>(res);
  },

  async fetchTrackSimilarity(
    trackId: number,
    featureSpace: FeatureSpaceType,
    scaling: ScalingType,
    isDemo: boolean,
    demoCount: number = 30000
  ): Promise<TrackSimilarityResponse> {
    const params = new URLSearchParams({
      feature_space: featureSpace,
      scaling,
      is_demo: String(isDemo),
      demo_count: String(demoCount),
    });
    const res = await fetch(`${API_BASE}/tracks/${trackId}/similarity?${params.toString()}`);
    return handleJson<TrackSimilarityResponse>(res);
  },

  async fetchAnalysisStatus(): Promise<AnalysisProgressResponse> {
    const res = await fetch(`${API_BASE}/analysis/status`);
    return handleJson<AnalysisProgressResponse>(res);
  },

  async startAnalysis(
    folderPath: string,
    preset: PresetType,
    policy: ReanalysisPolicy,
    maxTracks?: number | null,
    autoPrecompute: boolean = true
  ): Promise<AnalysisProgressResponse> {
    const res = await fetch(`${API_BASE}/analysis/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        folder_path: folderPath,
        preset,
        policy,
        max_tracks: maxTracks && maxTracks > 0 ? maxTracks : null,
        auto_precompute: autoPrecompute,
      }),
    });
    return handleJson<AnalysisProgressResponse>(res);
  },

  async setAutoPrecompute(enabled: boolean): Promise<{ status: string; auto_precompute: boolean }> {
    const res = await fetch(`${API_BASE}/analysis/auto-precompute`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ auto_precompute: enabled }),
    });
    return handleJson<{ status: string; auto_precompute: boolean }>(res);
  },

  async pauseAnalysis(): Promise<AnalysisProgressResponse> {
    const res = await fetch(`${API_BASE}/analysis/pause`, { method: "POST" });
    return handleJson<AnalysisProgressResponse>(res);
  },

  async resumeAnalysis(): Promise<AnalysisProgressResponse> {
    const res = await fetch(`${API_BASE}/analysis/resume`, { method: "POST" });
    return handleJson<AnalysisProgressResponse>(res);
  },

  async stopAnalysis(): Promise<AnalysisProgressResponse> {
    const res = await fetch(`${API_BASE}/analysis/stop`, { method: "POST" });
    return handleJson<AnalysisProgressResponse>(res);
  },

  async clearDatabase(): Promise<{ status: string; message: string; library_counts: Record<string, number> }> {
    const res = await fetch(`${API_BASE}/database`, {
      method: "DELETE",
      headers: { "X-Confirm-Destructive": "true" },
    });
    return handleJson<{ status: string; message: string; library_counts: Record<string, number> }>(res);
  },

  async fetchRecentFolders(): Promise<{ last_folder_path: string; recent_folders: string[] }> {
    const res = await fetch(`${API_BASE}/settings/folders`);
    return handleJson<{ last_folder_path: string; recent_folders: string[] }>(res);
  },

  async saveLastFolder(folderPath: string): Promise<{ last_folder_path: string; recent_folders: string[] }> {
    const res = await fetch(`${API_BASE}/settings/folders`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folder_path: folderPath }),
    });
    return handleJson<{ last_folder_path: string; recent_folders: string[] }>(res);
  },

  async fetchPrecomputeStatus(): Promise<PrecomputeStatusResponse> {
    const res = await fetch(`${API_BASE}/projection/cache/status`);
    return handleJson<PrecomputeStatusResponse>(res);
  },

  async startPrecompute(req?: StartPrecomputeRequest): Promise<PrecomputeStatusResponse> {
    const res = await fetch(`${API_BASE}/projection/cache/precompute`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req || {}),
    });
    return handleJson<PrecomputeStatusResponse>(res);
  },

  async cancelPrecompute(): Promise<PrecomputeStatusResponse> {
    const res = await fetch(`${API_BASE}/projection/cache/cancel`, { method: "POST" });
    return handleJson<PrecomputeStatusResponse>(res);
  },

  async fetchEnrichmentStatus(): Promise<EnrichmentProgressResponse> {
    const res = await fetch(`${API_BASE}/enrichment/status`);
    return handleJson<EnrichmentProgressResponse>(res);
  },

  async startEnrichment(req: EnrichmentStartRequest): Promise<EnrichmentProgressResponse> {
    const res = await fetch(`${API_BASE}/enrichment/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<EnrichmentProgressResponse>(res);
  },

  async pauseEnrichment(): Promise<EnrichmentProgressResponse> {
    const res = await fetch(`${API_BASE}/enrichment/pause`, { method: "POST" });
    return handleJson<EnrichmentProgressResponse>(res);
  },

  async resumeEnrichment(): Promise<EnrichmentProgressResponse> {
    const res = await fetch(`${API_BASE}/enrichment/resume`, { method: "POST" });
    return handleJson<EnrichmentProgressResponse>(res);
  },

  async stopEnrichment(): Promise<EnrichmentProgressResponse> {
    const res = await fetch(`${API_BASE}/enrichment/stop`, { method: "POST" });
    return handleJson<EnrichmentProgressResponse>(res);
  },

  async enrichSingleTrack(
    trackId: number,
    overrideGenre: boolean = false,
    overrideYear: boolean = false
  ): Promise<TrackDetailResponse> {
    const params = new URLSearchParams({
      override_genre: String(overrideGenre),
      override_year: String(overrideYear),
    });
    const res = await fetch(`${API_BASE}/tracks/${trackId}/enrich?${params.toString()}`, {
      method: "POST",
    });
    return handleJson<TrackDetailResponse>(res);
  },

  async fetchLastFmSetting(): Promise<LastFmSettingsResponse> {
    const res = await fetch(`${API_BASE}/settings/lastfm`);
    return handleJson<LastFmSettingsResponse>(res);
  },

  async updateLastFmSetting(
    payload: string | { api_key?: string; username?: string }
  ): Promise<LastFmSettingsResponse> {
    const body = typeof payload === "string" ? { api_key: payload } : payload;
    const res = await fetch(`${API_BASE}/settings/lastfm`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return handleJson<LastFmSettingsResponse>(res);
  },

  async fetchLastFmSyncStatus(): Promise<LastFmSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/lastfm/sync/status`);
    return handleJson<LastFmSyncStatusResponse>(res);
  },

  async startLastFmSync(
    mode: LastFmSyncMode = "INCREMENTAL",
    relinkExisting: boolean = true,
    months?: number
  ): Promise<LastFmSyncStatusResponse> {
    const body: { mode: LastFmSyncMode; relink_existing: boolean; months?: number } = {
      mode,
      relink_existing: relinkExisting,
    };
    if (mode === "RECENT" && months != null) {
      body.months = months;
    }
    const res = await fetch(`${API_BASE}/lastfm/sync/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return handleJson<LastFmSyncStatusResponse>(res);
  },

  async pauseLastFmSync(): Promise<LastFmSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/lastfm/sync/pause`, { method: "POST" });
    return handleJson<LastFmSyncStatusResponse>(res);
  },

  async resumeLastFmSync(): Promise<LastFmSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/lastfm/sync/resume`, { method: "POST" });
    return handleJson<LastFmSyncStatusResponse>(res);
  },

  async stopLastFmSync(): Promise<LastFmSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/lastfm/sync/stop`, { method: "POST" });
    return handleJson<LastFmSyncStatusResponse>(res);
  },

  async relinkLastFmLocalTracks(): Promise<LastFmSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/lastfm/sync/relink`, { method: "POST" });
    return handleJson<LastFmSyncStatusResponse>(res);
  },

  // -------------------------------------------------------------------------
  // TRAZA: FUENTE CANÓNICA DE SCROBBLES Y FEATURES IA
  // -------------------------------------------------------------------------
  async fetchTrazaSettings(): Promise<TrazaSettingsResponse> {
    const res = await fetch(`${API_BASE}/settings/traza`);
    return handleJson<TrazaSettingsResponse>(res);
  },

  async updateTrazaSettings(payload: {
    url?: string;
    token?: string;
  }): Promise<TrazaSettingsResponse> {
    const res = await fetch(`${API_BASE}/settings/traza`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return handleJson<TrazaSettingsResponse>(res);
  },

  async testTrazaConnection(payload?: {
    url?: string;
    token?: string;
  }): Promise<TrazaTestResponse> {
    const res = await fetch(`${API_BASE}/traza/test`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload ?? {}),
    });
    return handleJson<TrazaTestResponse>(res);
  },

  async pushFeaturesToTraza(forceAll: boolean = false): Promise<TrazaFeaturesPushResponse> {
    const res = await fetch(`${API_BASE}/traza/features/push?force_all=${String(forceAll)}`, {
      method: "POST",
    });
    return handleJson<TrazaFeaturesPushResponse>(res);
  },

  // -------------------------------------------------------------------------
  // PLEX MEDIA SERVER: ESTRELLAS (1-5★) Y TELEMETRÍA LOCAL (TASK-039)
  // -------------------------------------------------------------------------
  async fetchPlexSettings(): Promise<PlexSettingsResponse> {
    const res = await fetch(`${API_BASE}/settings/plex`);
    return handleJson<PlexSettingsResponse>(res);
  },

  async updatePlexSettings(payload: {
    source_mode?: PlexSourceMode;
    server_url?: string;
    token?: string;
    db_path?: string;
  }): Promise<PlexSettingsResponse> {
    const res = await fetch(`${API_BASE}/settings/plex`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return handleJson<PlexSettingsResponse>(res);
  },

  async testPlexConnection(payload?: {
    source_mode?: PlexSourceMode;
    server_url?: string;
    token?: string;
    db_path?: string;
  }): Promise<PlexTestResponse> {
    const res = await fetch(`${API_BASE}/plex/test`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    });
    return handleJson<PlexTestResponse>(res);
  },

  async fetchPlexSyncStatus(): Promise<PlexSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/plex/sync/status`);
    return handleJson<PlexSyncStatusResponse>(res);
  },

  async startPlexSync(sourceMode?: PlexSourceMode): Promise<PlexSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/plex/sync/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(sourceMode ? { source_mode: sourceMode } : {}),
    });
    return handleJson<PlexSyncStatusResponse>(res);
  },

  async stopPlexSync(): Promise<PlexSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/plex/sync/stop`, { method: "POST" });
    return handleJson<PlexSyncStatusResponse>(res);
  },

  async relinkPlexLocalTracks(): Promise<PlexSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/plex/sync/relink`, { method: "POST" });
    return handleJson<PlexSyncStatusResponse>(res);
  },

  async setTrackRating(
    trackId: number,
    userRating: number,
    timeoutMs: number = 15000
  ): Promise<TrackRatingUpdateResponse> {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(`${API_BASE}/tracks/${trackId}/rating`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_rating: userRating }),
        signal: controller.signal,
      });
      return await handleJson<TrackRatingUpdateResponse>(res);
    } finally {
      clearTimeout(timeoutId);
    }
  },

  // -------------------------------------------------------------------------
  // PIPELINE MAESTRO UNIFICADO (CENTRO DE PROCESAMIENTO Y FLOWCHART)
  // -------------------------------------------------------------------------
  async fetchPipelineStatus(timeoutMs: number = 15000): Promise<PipelineStatusResponse> {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(`${API_BASE}/pipeline/status`, { signal: controller.signal });
      return await handleJson<PipelineStatusResponse>(res);
    } finally {
      clearTimeout(timeoutId);
    }
  },

  async fetchPipelineEstimate(
    params: {
      folder_path: string;
      preset: PresetType;
      policy: ReanalysisPolicy;
      include_enrichment: boolean;
      include_lastfm_sync: boolean;
      include_plex_sync: boolean;
      include_projections: boolean;
      full_constellation_sweep: boolean;
      include_lyrics_rag: boolean;
      include_lyrics_llm: boolean;
    },
    signal?: AbortSignal
  ): Promise<PipelineEstimateResponse> {
    const qs = new URLSearchParams({
      folder_path: params.folder_path,
      preset: params.preset,
      policy: params.policy,
      include_enrichment: String(params.include_enrichment),
      include_lastfm_sync: String(params.include_lastfm_sync),
      include_plex_sync: String(params.include_plex_sync),
      include_projections: String(params.include_projections),
      full_constellation_sweep: String(params.full_constellation_sweep),
      include_lyrics_rag: String(params.include_lyrics_rag),
      include_lyrics_llm: String(params.include_lyrics_llm),
    });
    const res = await fetch(`${API_BASE}/pipeline/estimate?${qs.toString()}`, { signal });
    return await handleJson<PipelineEstimateResponse>(res);
  },

  async startPipeline(req: PipelineStartRequest): Promise<PipelineStatusResponse> {
    const res = await fetch(`${API_BASE}/pipeline/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<PipelineStatusResponse>(res);
  },

  async startPipelineProjectionsOnly(
    forceRefresh: boolean = false,
    fullConstellationSweep: boolean = false
  ): Promise<PipelineStatusResponse> {
    const params = new URLSearchParams({
      force_refresh: String(forceRefresh),
      full_constellation_sweep: String(fullConstellationSweep),
    });
    const res = await fetch(`${API_BASE}/pipeline/start-projections?${params.toString()}`, {
      method: "POST",
    });
    return handleJson<PipelineStatusResponse>(res);
  },

  async startPipelineConstellationsSweep(forceRefresh: boolean = false): Promise<PipelineStatusResponse> {
    const res = await fetch(`${API_BASE}/pipeline/start-constellations-sweep?force_refresh=${forceRefresh}`, {
      method: "POST",
    });
    return handleJson<PipelineStatusResponse>(res);
  },

  async pausePipeline(): Promise<PipelineStatusResponse> {
    const res = await fetch(`${API_BASE}/pipeline/pause`, { method: "POST" });
    return handleJson<PipelineStatusResponse>(res);
  },

  async resumePipeline(): Promise<PipelineStatusResponse> {
    const res = await fetch(`${API_BASE}/pipeline/resume`, { method: "POST" });
    return handleJson<PipelineStatusResponse>(res);
  },

  async stopPipeline(): Promise<PipelineStatusResponse> {
    const res = await fetch(`${API_BASE}/pipeline/stop`, { method: "POST" });
    return handleJson<PipelineStatusResponse>(res);
  },

  // =========================================================================
  // LABORATORIO ACÚSTICO / AUDIO-LLM (TASK-022)
  // =========================================================================

  async fetchAudioLabStatus(): Promise<AudioLabStatusResponse> {
    const res = await fetch(`${API_BASE}/audio-lab/status`);
    return handleJson<AudioLabStatusResponse>(res);
  },

  async loadAudioLabModel(
    modelId: string = "qwen2_audio",
    precision: "float16" | "bfloat16" = "float16"
  ): Promise<{ status: string; message: string }> {
    const res = await fetch(`${API_BASE}/audio-lab/load`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId, precision }),
    });
    return handleJson<{ status: string; message: string }>(res);
  },

  async unloadAudioLabModel(): Promise<{ status: string; message: string }> {
    const res = await fetch(`${API_BASE}/audio-lab/unload`, { method: "POST" });
    return handleJson<{ status: string; message: string }>(res);
  },

  async searchAudioLabTracks(query: string = "", limit: number = 25): Promise<TrackSearchResultItem[]> {
    const params = new URLSearchParams({ q: query, limit: String(limit) });
    const res = await fetch(`${API_BASE}/audio-lab/tracks/search?${params.toString()}`);
    return handleJson<TrackSearchResultItem[]>(res);
  },

  async queryAudioLab(req: AudioLabQueryRequest): Promise<AudioLabQueryResponse> {
    const res = await fetch(`${API_BASE}/audio-lab/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<AudioLabQueryResponse>(res);
  },

  async saveAudioLabTags(req: AudioLabSaveTagsRequest): Promise<{ status: string; message: string; tags_saved: string[] }> {
    const res = await fetch(`${API_BASE}/audio-lab/save-tags`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<{ status: string; message: string; tags_saved: string[] }>(res);
  },

  async checkHealth(timeoutMs: number = 10000): Promise<{ status: string }> {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(`${API_BASE}/health`, { signal: controller.signal });
      return await handleJson<{ status: string }>(res);
    } finally {
      clearTimeout(timeoutId);
    }
  },

  async fetchSystemMetrics(timeoutMs: number = 4000): Promise<SystemMetricsResponse> {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(`${API_BASE}/system/metrics`, { signal: controller.signal });
      return await handleJson<SystemMetricsResponse>(res);
    } finally {
      clearTimeout(timeoutId);
    }
  },

  // --- Letras, Base de Datos Temática, LLM Local y Chatbot RAG ---

  async getLyricsSettings(refresh: boolean = false): Promise<LyricsSettingsResponse> {
    const query = refresh ? "?refresh=true" : "";
    const res = await fetch(`${API_BASE}/settings/lyrics${query}`);
    return handleJson<LyricsSettingsResponse>(res);
  },

  async updateLyricsSettings(req: LyricsSettingsUpdateRequest): Promise<LyricsSettingsResponse> {
    const res = await fetch(`${API_BASE}/settings/lyrics`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<LyricsSettingsResponse>(res);
  },

  async startLyricsCapture(req: LyricsCaptureStartRequest): Promise<LyricsCaptureStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/capture/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<LyricsCaptureStatusResponse>(res);
  },

  async pauseLyricsCapture(): Promise<LyricsCaptureStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/capture/pause`, { method: "POST" });
    return handleJson<LyricsCaptureStatusResponse>(res);
  },

  async resumeLyricsCapture(): Promise<LyricsCaptureStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/capture/resume`, { method: "POST" });
    return handleJson<LyricsCaptureStatusResponse>(res);
  },

  async stopLyricsCapture(): Promise<LyricsCaptureStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/capture/stop`, { method: "POST" });
    return handleJson<LyricsCaptureStatusResponse>(res);
  },

  async getLyricsCaptureStatus(): Promise<LyricsCaptureStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/capture/status`);
    return handleJson<LyricsCaptureStatusResponse>(res);
  },

  async captureSingleTrackLyrics(trackId: number): Promise<TrackLyricsDetailResponse> {
    const res = await fetch(`${API_BASE}/tracks/${trackId}/lyrics/capture`, { method: "POST" });
    return handleJson<TrackLyricsDetailResponse>(res);
  },

  async lookupTrackGenius(trackId: number): Promise<GeniusLookupResponse> {
    const res = await fetch(`${API_BASE}/tracks/${trackId}/lyrics/genius-lookup`);
    return handleJson<GeniusLookupResponse>(res);
  },

  async saveManualTrackLyrics(
    trackId: number,
    payload: ManualLyricsUpdateRequest
  ): Promise<TrackLyricsDetailResponse> {
    const res = await fetch(`${API_BASE}/tracks/${trackId}/lyrics`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return handleJson<TrackLyricsDetailResponse>(res);
  },

  async startLyricsLLM(req: LyricsLLMStartRequest): Promise<LyricsLLMStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/llm/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<LyricsLLMStatusResponse>(res);
  },

  async pauseLyricsLLM(): Promise<LyricsLLMStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/llm/pause`, { method: "POST" });
    return handleJson<LyricsLLMStatusResponse>(res);
  },

  async resumeLyricsLLM(): Promise<LyricsLLMStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/llm/resume`, { method: "POST" });
    return handleJson<LyricsLLMStatusResponse>(res);
  },

  async stopLyricsLLM(): Promise<LyricsLLMStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/llm/stop`, { method: "POST" });
    return handleJson<LyricsLLMStatusResponse>(res);
  },

  async getLyricsLLMStatus(): Promise<LyricsLLMStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/llm/status`);
    return handleJson<LyricsLLMStatusResponse>(res);
  },

  async startAlbumLyricsLLM(req: AlbumLyricsLLMStartRequest): Promise<AlbumLyricsLLMStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/albums/llm/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<AlbumLyricsLLMStatusResponse>(res);
  },

  async pauseAlbumLyricsLLM(): Promise<AlbumLyricsLLMStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/albums/llm/pause`, { method: "POST" });
    return handleJson<AlbumLyricsLLMStatusResponse>(res);
  },

  async resumeAlbumLyricsLLM(): Promise<AlbumLyricsLLMStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/albums/llm/resume`, { method: "POST" });
    return handleJson<AlbumLyricsLLMStatusResponse>(res);
  },

  async stopAlbumLyricsLLM(): Promise<AlbumLyricsLLMStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/albums/llm/stop`, { method: "POST" });
    return handleJson<AlbumLyricsLLMStatusResponse>(res);
  },

  async getAlbumLyricsLLMStatus(): Promise<AlbumLyricsLLMStatusResponse> {
    const res = await fetch(`${API_BASE}/lyrics/albums/llm/status`);
    return handleJson<AlbumLyricsLLMStatusResponse>(res);
  },

  async getLyricAlbums(
    queryParams: {
      q?: string;
      macro_theme_id?: number | null;
      macro_genre_id?: number | null;
      min_rating?: number | null;
      max_rating?: number | null;
      min_plays?: number | null;
      max_plays?: number | null;
      min_added_date?: string | null;
      max_added_date?: string | null;
      sort_by?: LyricsAlbumSortBy | string;
      sort_dir?: SortDirection;
      limit?: number;
      offset?: number;
    },
    options?: { signal?: AbortSignal }
  ): Promise<LyricAlbumsListResponse> {
    const params = new URLSearchParams();
    if (queryParams.q) params.set("q", queryParams.q);
    if (queryParams.macro_theme_id != null) params.set("macro_theme_id", String(queryParams.macro_theme_id));
    if (queryParams.macro_genre_id != null && queryParams.macro_genre_id > 0) {
      params.set("macro_genre_id", String(queryParams.macro_genre_id));
    }
    if (queryParams.min_rating != null) params.set("min_rating", String(queryParams.min_rating));
    if (queryParams.max_rating != null) params.set("max_rating", String(queryParams.max_rating));
    if (queryParams.min_plays != null) params.set("min_plays", String(queryParams.min_plays));
    if (queryParams.max_plays != null) params.set("max_plays", String(queryParams.max_plays));
    if (queryParams.min_added_date) params.set("min_added_date", queryParams.min_added_date);
    if (queryParams.max_added_date) params.set("max_added_date", queryParams.max_added_date);
    if (queryParams.sort_by) params.set("sort_by", queryParams.sort_by);
    if (queryParams.sort_dir) params.set("sort_dir", queryParams.sort_dir);
    if (queryParams.limit != null) params.set("limit", String(queryParams.limit));
    if (queryParams.offset != null) params.set("offset", String(queryParams.offset));
    const res = await fetch(`${API_BASE}/lyrics/albums?${params.toString()}`, {
      signal: options?.signal,
    });
    return handleJson<LyricAlbumsListResponse>(res);
  },

  async getLyricAlbumById(albumId: number): Promise<LyricAlbumProfileItem> {
    const res = await fetch(`${API_BASE}/lyrics/albums/${albumId}`);
    return handleJson<LyricAlbumProfileItem>(res);
  },

  async analyzeSingleAlbumLyrics(
    albumId: number,
    backend: "auto" | "ollama" = "auto",
    modelName?: string | null
  ): Promise<LyricAlbumProfileItem> {
    const params = new URLSearchParams({ backend });
    if (modelName) params.set("model_name", modelName);
    const res = await fetch(`${API_BASE}/lyrics/albums/${albumId}/analyze?${params.toString()}`, {
      method: "POST",
    });
    return handleJson<LyricAlbumProfileItem>(res);
  },

  async reprocessAlbumTracksLyrics(
    albumId: number,
    backend: "auto" | "ollama" = "auto",
    modelName?: string | null,
    reanalyzeAlbum: boolean = false,
    useAlbumContext: boolean = true,
    analyzeAlbumFirst: boolean = false
  ): Promise<AlbumReprocessTracksResponse> {
    const params = new URLSearchParams({ backend });
    if (modelName) params.set("model_name", modelName);
    if (reanalyzeAlbum) params.set("reanalyze_album", "true");
    if (!useAlbumContext) params.set("use_album_context", "false");
    if (analyzeAlbumFirst) params.set("analyze_album_first", "true");
    const res = await fetch(
      `${API_BASE}/lyrics/albums/${albumId}/reprocess-tracks?${params.toString()}`,
      {
        method: "POST",
      }
    );
    return handleJson<AlbumReprocessTracksResponse>(res);
  },

  async rebuildLyricsTopics(): Promise<{ status: string; clustered_topics: number }> {
    const res = await fetch(`${API_BASE}/lyrics/topics/rebuild`, { method: "POST" });
    return handleJson<{ status: string; clustered_topics: number }>(res);
  },

  async clearLyricsDatabase(
    target: "all" | "lyrics" | "tracks_llm" | "albums" = "all"
  ): Promise<LyricsLibrarySummary> {
    const res = await fetch(`${API_BASE}/lyrics/database?target=${encodeURIComponent(target)}`, {
      method: "DELETE",
      headers: { "X-Confirm-Destructive": "true" },
    });
    return handleJson<LyricsLibrarySummary>(res);
  },

  async analyzeSingleTrackLyrics(
    trackId: number,
    backend: string = "auto",
    modelName?: string | null
  ): Promise<TrackLyricsDetailResponse> {
    const params = new URLSearchParams({ backend });
    if (modelName) params.set("model_name", modelName);
    const res = await fetch(`${API_BASE}/tracks/${trackId}/lyrics/analyze?${params.toString()}`, {
      method: "POST",
    });
    return handleJson<TrackLyricsDetailResponse>(res);
  },

  async getTrackLyrics(trackId: number): Promise<TrackLyricsDetailResponse> {
    const res = await fetch(`${API_BASE}/tracks/${trackId}/lyrics`);
    return handleJson<TrackLyricsDetailResponse>(res);
  },

  async getLyricsDatabaseOverview(
    macroThemeId?: number | null,
    topicsLimit: number = 120
  ): Promise<LyricsDatabaseOverviewResponse> {
    const params = new URLSearchParams({ topics_limit: String(topicsLimit) });
    if (macroThemeId !== undefined && macroThemeId !== null) {
      params.set("macro_theme_id", String(macroThemeId));
    }
    const res = await fetch(`${API_BASE}/lyrics/database/overview?${params.toString()}`);
    return handleJson<LyricsDatabaseOverviewResponse>(res);
  },

  async searchLyricsDatabase(
    queryParams: {
      q?: string;
      macro_theme_id?: number | null;
      topic_id?: number | null;
      macro_genre_id?: number | null;
      language?: string | null;
      status?: string | null;
      min_valence?: number | null;
      max_valence?: number | null;
      min_rating?: number | null;
      max_rating?: number | null;
      min_plays?: number | null;
      max_plays?: number | null;
      min_added_date?: string | null;
      max_added_date?: string | null;
      sort_by?: LyricsTrackSortBy | string;
      sort_dir?: SortDirection;
      limit?: number;
      offset?: number;
    },
    options?: { signal?: AbortSignal }
  ): Promise<LyricsDatabaseSearchResponse> {
    const params = new URLSearchParams();
    if (queryParams.q) params.set("q", queryParams.q);
    if (queryParams.macro_theme_id !== undefined && queryParams.macro_theme_id !== null) {
      params.set("macro_theme_id", String(queryParams.macro_theme_id));
    }
    if (queryParams.topic_id !== undefined && queryParams.topic_id !== null) {
      params.set("topic_id", String(queryParams.topic_id));
    }
    if (queryParams.macro_genre_id !== undefined && queryParams.macro_genre_id !== null && queryParams.macro_genre_id > 0) {
      params.set("macro_genre_id", String(queryParams.macro_genre_id));
    }
    if (queryParams.language) params.set("language", queryParams.language);
    if (queryParams.status) params.set("status", queryParams.status);
    if (queryParams.min_valence !== undefined && queryParams.min_valence !== null) {
      params.set("min_valence", String(queryParams.min_valence));
    }
    if (queryParams.max_valence !== undefined && queryParams.max_valence !== null) {
      params.set("max_valence", String(queryParams.max_valence));
    }
    if (queryParams.min_rating !== undefined && queryParams.min_rating !== null) {
      params.set("min_rating", String(queryParams.min_rating));
    }
    if (queryParams.max_rating !== undefined && queryParams.max_rating !== null) {
      params.set("max_rating", String(queryParams.max_rating));
    }
    if (queryParams.min_plays !== undefined && queryParams.min_plays !== null) {
      params.set("min_plays", String(queryParams.min_plays));
    }
    if (queryParams.max_plays !== undefined && queryParams.max_plays !== null) {
      params.set("max_plays", String(queryParams.max_plays));
    }
    if (queryParams.min_added_date) {
      params.set("min_added_date", queryParams.min_added_date);
    }
    if (queryParams.max_added_date) {
      params.set("max_added_date", queryParams.max_added_date);
    }
    if (queryParams.sort_by) params.set("sort_by", queryParams.sort_by);
    if (queryParams.sort_dir) params.set("sort_dir", queryParams.sort_dir);
    params.set("limit", String(queryParams.limit ?? 50));
    params.set("offset", String(queryParams.offset ?? 0));
    const res = await fetch(`${API_BASE}/lyrics/database/search?${params.toString()}`, {
      signal: options?.signal,
    });
    return handleJson<LyricsDatabaseSearchResponse>(res);
  },

  async listChatSessions(limit: number = 50, q?: string): Promise<ChatSessionListResponse> {
    const params = new URLSearchParams({ limit: String(limit) });
    if (q && q.trim()) params.set("q", q.trim());
    const res = await fetch(`${API_BASE}/chat/sessions?${params.toString()}`);
    return handleJson<ChatSessionListResponse>(res);
  },

  async createChatSession(title: string = "Nueva conversación"): Promise<ChatSessionSummary> {
    const res = await fetch(`${API_BASE}/chat/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    });
    return handleJson<ChatSessionSummary>(res);
  },

  async getChatSession(sessionId: string): Promise<ChatSessionDetailResponse> {
    const res = await fetch(`${API_BASE}/chat/sessions/${encodeURIComponent(sessionId)}`);
    return handleJson<ChatSessionDetailResponse>(res);
  },

  async updateChatSession(
    sessionId: string,
    payload: { title?: string; pinned?: boolean }
  ): Promise<ChatSessionSummary> {
    const res = await fetch(`${API_BASE}/chat/sessions/${encodeURIComponent(sessionId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return handleJson<ChatSessionSummary>(res);
  },

  async deleteChatSession(sessionId: string): Promise<{ status: string; id: string }> {
    const res = await fetch(`${API_BASE}/chat/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
    });
    return handleJson<{ status: string; id: string }>(res);
  },

  async pruneChatSessions(olderThanDays: number = 30): Promise<ChatSessionPruneResponse> {
    const res = await fetch(`${API_BASE}/chat/sessions/prune`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ older_than_days: olderThanDays }),
    });
    return handleJson<ChatSessionPruneResponse>(res);
  },

  async streamLyricsChat(
    req: LyricsChatRequest,
    callbacks: {
      onSession?: (session: { session_id: string; title: string }) => void;
      onStatus?: (detail: string) => void;
      onReasoningDelta?: (delta: string, model?: string) => void;
      onMeta?: (meta: Omit<LyricsChatResponse, "answer" | "latency_ms" | "truncated">) => void;
      onDelta?: (delta: string) => void;
      onResetDelta?: () => void;
      signal?: AbortSignal;
    }
  ): Promise<LyricsChatResponse> {
    const res = await fetch(`${API_BASE}/lyrics/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
      signal: callbacks.signal,
    });

    if (!res.ok) {
      throw new Error(await extractHttpErrorMessage(res));
    }

    if (!res.body) {
      throw new Error("El servidor no devolvió un flujo de respuesta legible.");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let finalResponse: LyricsChatResponse | null = null;
    let accumulatedAnswer = "";
    let lastMeta: Omit<LyricsChatResponse, "answer" | "latency_ms" | "truncated"> | null = null;

    const processBlock = (rawBlock: string) => {
      const lines = rawBlock.split(/\r?\n/);
      let eventName = "message";
      const dataLines: string[] = [];
      for (const line of lines) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (dataLines.length === 0) return;
      const rawData = dataLines.join("\n");
      let parsed: Record<string, unknown>;
      try {
        parsed = JSON.parse(rawData);
      } catch {
        return;
      }

      if (eventName === "session") {
        if (typeof parsed.session_id === "string" && parsed.session_id.trim()) {
          callbacks.onSession?.({
            session_id: parsed.session_id.trim(),
            title: typeof parsed.title === "string" ? parsed.title : "Nueva conversación",
          });
        }
      } else if (eventName === "status") {
        if (typeof parsed.detail === "string" && parsed.detail.trim()) {
          callbacks.onStatus?.(parsed.detail.trim());
        }
      } else if (eventName === "reasoning_delta") {
        const chunk = typeof parsed.content === "string" ? parsed.content : "";
        if (chunk) {
          callbacks.onReasoningDelta?.(
            chunk,
            typeof parsed.model === "string" ? parsed.model : undefined
          );
        }
      } else if (eventName === "meta") {
        lastMeta = parsed as unknown as Omit<LyricsChatResponse, "answer" | "latency_ms" | "truncated">;
        callbacks.onMeta?.(lastMeta);
      } else if (eventName === "reset_delta") {
        accumulatedAnswer = "";
        callbacks.onResetDelta?.();
      } else if (eventName === "delta") {
        const chunk = typeof parsed.content === "string" ? parsed.content : "";
        if (chunk) {
          accumulatedAnswer += chunk;
          callbacks.onDelta?.(chunk);
        }
      } else if (eventName === "error") {
        const detail = typeof parsed.detail === "string" ? parsed.detail : "Error en el servidor LLM";
        throw new Error(detail);
      } else if (eventName === "done") {
        finalResponse = parsed as unknown as LyricsChatResponse;
      }
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop() ?? "";
        for (const block of blocks) {
          if (block.trim()) processBlock(block);
        }
      }

      if (buffer.trim()) {
        processBlock(buffer);
      }
    } finally {
      try {
        reader.releaseLock();
      } catch {
        // ignore if already released
      }
    }

    if (finalResponse) {
      return finalResponse;
    }

    if (!accumulatedAnswer.trim()) {
      throw new Error("La conexión se interrumpió antes de recibir respuesta del servidor.");
    }

    const partialSuffix = "Conexión interrumpida — respuesta parcial";
    const answerWithNotice = accumulatedAnswer.includes(partialSuffix)
      ? accumulatedAnswer
      : `${accumulatedAnswer}\n\n_(${partialSuffix}.)_`;
    const fallbackMeta = lastMeta as Omit<LyricsChatResponse, "answer" | "latency_ms" | "truncated"> | null;
    return {
      answer: answerWithNotice,
      matched_tracks: fallbackMeta?.matched_tracks ?? [],
      matched_track_ids: fallbackMeta?.matched_track_ids ?? [],
      detected_filters: fallbackMeta?.detected_filters ?? {},
      retrieval_steps: fallbackMeta?.retrieval_steps ?? [],
      used_backend: fallbackMeta?.used_backend ?? "auto",
      used_model: fallbackMeta?.used_model ?? "",
      latency_ms: 0,
      truncated: true,
    };
  },

  async getLyricsChatSuggestions(
    count: number = 6,
    macroThemeId?: number | null,
    topicId?: number | null
  ): Promise<LyricsInitialSuggestionsResponse> {
    const params = new URLSearchParams({ count: String(count) });
    if (macroThemeId !== undefined && macroThemeId !== null) {
      params.set("macro_theme_id", String(macroThemeId));
    }
    if (topicId !== undefined && topicId !== null) {
      params.set("topic_id", String(topicId));
    }
    const res = await fetch(`${API_BASE}/lyrics/chat/suggestions?${params.toString()}`);
    return handleJson<LyricsInitialSuggestionsResponse>(res);
  },

  async generateLyricsChatFollowups(
    req: LyricsChatFollowupRequest
  ): Promise<LyricsChatFollowupResponse> {
    const res = await fetch(`${API_BASE}/lyrics/chat/followups`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<LyricsChatFollowupResponse>(res);
  },

  // --- Descubrimiento & Recomendaciones Híbridas ---

  async fetchRecommendationsGraphStatus(): Promise<RecommendationGraphSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/recommendations/graph/status`);
    return handleJson<RecommendationGraphSyncStatusResponse>(res);
  },

  async startRecommendationsGraphSync(
    req?: RecommendationGraphSyncStartRequest
  ): Promise<RecommendationGraphSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/recommendations/graph/sync/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req || {}),
    });
    return handleJson<RecommendationGraphSyncStatusResponse>(res);
  },

  async pauseRecommendationsGraphSync(): Promise<RecommendationGraphSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/recommendations/graph/sync/pause`, { method: "POST" });
    return handleJson<RecommendationGraphSyncStatusResponse>(res);
  },

  async resumeRecommendationsGraphSync(): Promise<RecommendationGraphSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/recommendations/graph/sync/resume`, { method: "POST" });
    return handleJson<RecommendationGraphSyncStatusResponse>(res);
  },

  async stopRecommendationsGraphSync(): Promise<RecommendationGraphSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/recommendations/graph/sync/stop`, { method: "POST" });
    return handleJson<RecommendationGraphSyncStatusResponse>(res);
  },

  async fetchRecommendations(params: {
    scope?: RecommendationScope;
    category?: RecommendationCategory;
    seed_window?: RecommendationSeedWindow;
    social_weight?: number;
    max_plays?: number;
    require_unheard_plex?: boolean;
    forgotten_days?: number;
    search?: string;
    limit?: number;
  }, options?: { signal?: AbortSignal }): Promise<RecommendationListResponse> {
    const q = new URLSearchParams();
    if (params.scope) q.set("scope", params.scope);
    if (params.category) q.set("category", params.category);
    if (params.seed_window) q.set("seed_window", params.seed_window);
    if (params.social_weight !== undefined) q.set("social_weight", String(params.social_weight));
    if (params.max_plays !== undefined) q.set("max_plays", String(params.max_plays));
    if (params.require_unheard_plex !== undefined) {
      q.set("require_unheard_plex", String(params.require_unheard_plex));
    }
    if (params.forgotten_days !== undefined) q.set("forgotten_days", String(params.forgotten_days));
    if (params.search) q.set("search", params.search);
    if (params.limit !== undefined) q.set("limit", String(params.limit));
    const res = await fetch(`${API_BASE}/recommendations?${q.toString()}`, {
      signal: options?.signal,
    });
    return handleJson<RecommendationListResponse>(res);
  },

  async fetchRecommendationEntityDetail(params: {
    scope: RecommendationScope;
    entity_type: "artist" | "album" | "track";
    artist: string;
    title?: string;
    album?: string;
    track_id?: number | null;
  }): Promise<RecommendationEntityDetailResponse> {
    const q = new URLSearchParams({
      scope: params.scope,
      entity_type: params.entity_type,
      artist: params.artist,
    });
    if (params.title) q.set("title", params.title);
    if (params.album) q.set("album", params.album);
    if (params.track_id != null && params.track_id > 0) {
      q.set("track_id", String(params.track_id));
    }
    const res = await fetch(`${API_BASE}/recommendations/entity-detail?${q.toString()}`);
    return handleJson<RecommendationEntityDetailResponse>(res);
  },

  async resolveExternalPreview(
    req: ExternalPreviewResolveRequest
  ): Promise<ExternalPreviewResolveResponse> {
    const res = await fetch(`${API_BASE}/recommendations/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<ExternalPreviewResolveResponse>(res);
  },

  async saveRecommendationFeedback(
    req: RecommendationFeedbackRequest
  ): Promise<{ entity_key: string; status: string }> {
    const res = await fetch(`${API_BASE}/recommendations/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<{ entity_key: string; status: string }>(res);
  },

  async fetchRecommendationsWishlist(
    includeAcquired: boolean = true,
    includeDismissed: boolean = false
  ): Promise<RecommendationWishlistResponse> {
    const q = new URLSearchParams({
      include_acquired: String(includeAcquired),
      include_dismissed: String(includeDismissed),
    });
    const res = await fetch(`${API_BASE}/recommendations/wishlist?${q.toString()}`);
    return handleJson<RecommendationWishlistResponse>(res);
  },

  async reconcileRecommendationsWishlist(): Promise<RecommendationWishlistResponse> {
    const res = await fetch(`${API_BASE}/recommendations/wishlist/reconcile`, {
      method: "POST",
    });
    return handleJson<RecommendationWishlistResponse>(res);
  },

  async exportRecommendationsM3u(trackIds: number[], playlistName: string): Promise<Blob> {
    const res = await fetch(`${API_BASE}/recommendations/export-m3u`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ track_ids: trackIds, playlist_name: playlistName }),
    });
    if (!res.ok) {
      throw new Error(await extractHttpErrorMessage(res));
    }
    return res.blob();
  },

  async fetchNewReleases(params: {
    release_tab?: NewReleasesTabMode;
    source_filter?: NewReleasesSourceFilter;
    record_types?: NewReleasesRecordTypes;
    recency_days?: number;
    sort_by?: NewReleasesSortBy;
    seed_window?: RecommendationSeedWindow;
    hide_in_library?: boolean;
    search?: string;
    limit?: number;
  }, options?: { signal?: AbortSignal }): Promise<NewReleasesListResponse> {
    const q = new URLSearchParams();
    if (params.release_tab) q.set("release_tab", params.release_tab);
    if (params.source_filter) q.set("source_filter", params.source_filter);
    if (params.record_types) q.set("record_types", params.record_types);
    if (params.recency_days !== undefined) q.set("recency_days", String(params.recency_days));
    if (params.sort_by) q.set("sort_by", params.sort_by);
    if (params.seed_window) q.set("seed_window", params.seed_window);
    if (params.hide_in_library !== undefined) {
      q.set("hide_in_library", String(params.hide_in_library));
    }
    if (params.search) q.set("search", params.search);
    if (params.limit !== undefined) q.set("limit", String(params.limit));
    const res = await fetch(`${API_BASE}/recommendations/new-releases?${q.toString()}`, {
      signal: options?.signal,
    });
    return handleJson<NewReleasesListResponse>(res);
  },

  async fetchNewReleasesSyncStatus(): Promise<NewReleasesSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/recommendations/new-releases/sync/status`);
    return handleJson<NewReleasesSyncStatusResponse>(res);
  },

  async startNewReleasesSync(
    req?: NewReleasesSyncStartRequest
  ): Promise<NewReleasesSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/recommendations/new-releases/sync/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req || {}),
    });
    return handleJson<NewReleasesSyncStatusResponse>(res);
  },

  async stopNewReleasesSync(): Promise<NewReleasesSyncStatusResponse> {
    const res = await fetch(`${API_BASE}/recommendations/new-releases/sync/stop`, {
      method: "POST",
    });
    return handleJson<NewReleasesSyncStatusResponse>(res);
  },

  // --- Taxonomía Jerárquica de Géneros (2 niveles vía LM Studio) ---

  async getGenreTaxonomySummary(): Promise<GenreTaxonomySummaryResponse> {
    const res = await fetch(`${API_BASE}/taxonomy/genres/summary`);
    return handleJson<GenreTaxonomySummaryResponse>(res);
  },

  async getGenreTaxonomyStatus(probeLlm: boolean = false): Promise<GenreTaxonomyStatusResponse> {
    const q = probeLlm ? "?probe_llm=true" : "";
    const res = await fetch(`${API_BASE}/taxonomy/genres/status${q}`);
    return handleJson<GenreTaxonomyStatusResponse>(res);
  },

  async startGenreTaxonomy(
    req?: GenreTaxonomyStartRequest
  ): Promise<GenreTaxonomyStatusResponse> {
    const res = await fetch(`${API_BASE}/taxonomy/genres/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req || {}),
    });
    return handleJson<GenreTaxonomyStatusResponse>(res);
  },

  async pauseGenreTaxonomy(): Promise<GenreTaxonomyStatusResponse> {
    const res = await fetch(`${API_BASE}/taxonomy/genres/pause`, { method: "POST" });
    return handleJson<GenreTaxonomyStatusResponse>(res);
  },

  async resumeGenreTaxonomy(): Promise<GenreTaxonomyStatusResponse> {
    const res = await fetch(`${API_BASE}/taxonomy/genres/resume`, { method: "POST" });
    return handleJson<GenreTaxonomyStatusResponse>(res);
  },

  async stopGenreTaxonomy(): Promise<GenreTaxonomyStatusResponse> {
    const res = await fetch(`${API_BASE}/taxonomy/genres/stop`, { method: "POST" });
    return handleJson<GenreTaxonomyStatusResponse>(res);
  },

  async clearGenreTaxonomy(): Promise<GenreTaxonomySummaryResponse> {
    const res = await fetch(`${API_BASE}/taxonomy/genres`, { method: "DELETE" });
    return handleJson<GenreTaxonomySummaryResponse>(res);
  },

  // --- Asesor Explicativo Bajo Demanda en Descubrimiento ---

  async explainDiscoverRecommendation(
    req: DiscoverAdvisorExplainRequest
  ): Promise<DiscoverAdvisorExplainResponse> {
    const res = await fetch(`${API_BASE}/recommendations/advisor/explain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<DiscoverAdvisorExplainResponse>(res);
  },

  async generateDiscoverBriefing(
    req: DiscoverAdvisorBriefingRequest
  ): Promise<DiscoverAdvisorBriefingResponse> {
    const res = await fetch(`${API_BASE}/recommendations/advisor/briefing`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<DiscoverAdvisorBriefingResponse>(res);
  },

  // --- Pestaña Experimentos: Puente Sonoro (Transición A -> B) ---

  async searchExperimentTracks(
    query: string = "",
    limit: number = 25,
    randomPair: boolean = false
  ): Promise<ExperimentTrackPickerItem[]> {
    const params = new URLSearchParams({
      q: query,
      limit: String(limit),
      random_pair: String(randomPair),
    });
    const res = await fetch(`${API_BASE}/experiments/tracks/search?${params.toString()}`);
    return handleJson<ExperimentTrackPickerItem[]>(res);
  },

  async computeTrackTransition(
    req: TrackTransitionRequest
  ): Promise<TrackTransitionResponse> {
    const res = await fetch(`${API_BASE}/experiments/transition`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    return handleJson<TrackTransitionResponse>(res);
  },

  async fetchMostDissimilarTrack(
    trackId: number,
    mode: string = "hybrid",
    avoidSameArtist: boolean = true,
    excludeIds: number[] = []
  ): Promise<ExperimentDissimilarTrackResponse> {
    const params = new URLSearchParams({
      mode,
      avoid_same_artist: String(avoidSameArtist),
    });
    if (excludeIds.length > 0) {
      params.set("exclude_ids", excludeIds.join(","));
    }
    const res = await fetch(
      `${API_BASE}/experiments/tracks/${trackId}/most-dissimilar?${params.toString()}`
    );
    return handleJson<ExperimentDissimilarTrackResponse>(res);
  },

  async scanAcousticDuplicates(req?: DuplicateScanRequest): Promise<DuplicateScanResponse> {
    const res = await fetch(`${API_BASE}/experiments/duplicates/scan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req || {}),
    });
    return handleJson<DuplicateScanResponse>(res);
  },
};
