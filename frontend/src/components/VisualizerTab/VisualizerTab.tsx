import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, AlertCircle, Compass, Dices, Flame, HelpCircle, Orbit, Palette, RefreshCw, Search, Sliders, SlidersHorizontal, Sparkles, Star, Tag, Zap } from "lucide-react";
import { apiClient } from "../../api/client";
import {
  CANONICAL_LYRIC_THEMES,
  CameraProjectionType,
  ClusteringMethodType,
  ClusteringSpaceType,
  ColormapName,
  ConstellationClusterSummary,
  ConstellationResponse,
  FeatureSpaceType,
  ListeningFilterMode,
  PrecomputeStatusResponse,
  ProjectionResponse,
  ScalingType,
  SphereFilterMode,
  TrackDetailResponse,
  TrackSimilarityResponse,
  TrackSummaryNode,
} from "../../types";
import { COLORMAP_OPTIONS, getColormapCssGradient } from "../../utils/colormaps";
import { CANONICAL_MACRO_GENRES } from "../../utils/macroGenres";
import { getUiPreferences, updateUiPreference } from "../../utils/uiPreferences";
import {
  EXCLUDED_AXIS_METRICS,
  computeColorRange,
  decomposeMetricKey,
  getActivePresetId,
  getMetricLabel,
  MANUAL_AXES_PRESETS,
  ManualAxesPreset,
  resolvePresetAxisKey,
} from "../../utils/scaling";
import { BackdropArt, hexToRgba } from "../LyricsTab/macroThemeVisuals";
import { PointCloudCanvas } from "./PointCloudCanvas";
import { TrackInspectorPanel } from "./TrackInspectorPanel";
import { AlgorithmExplainerModal, GuideTabId } from "./AlgorithmExplainerModal";
import { AxisMetricControl } from "./AxisMetricControl";
import { TrackSearchBar } from "./TrackSearchBar";
import { ConstellationControlPanel } from "./ConstellationControlPanel";
import "./VisualizerSoulTheme.css";

type SpatialMode = "umap" | "manual";
type ColorLensMode =
  | "constellations"
  | "fourth_dimension"
  | "macro_genre"
  | "lyric_theme"
  | "listening_heatmap";

const DIMENSIONS: 3 = 3;
const CAMERA_PROJECTION: CameraProjectionType = "perspective";
const FEATURE_SPACE: FeatureSpaceType = "ultra_hybrid";
const PROJECTION_SCALING: ScalingType = "robust";
const CLUSTERING_METHOD: ClusteringMethodType = "hdbscan";
const CLUSTERING_SPACE: ClusteringSpaceType = "spatial_3d";
const POINT_SIZE = 3.6;

export interface VisualizerFocusRequest {
  trackIds: number[];
  primaryTrackId?: number;
  nonce: number;
}

interface VisualizerTabProps {
  onNavigateToProcessing?: () => void;
  onAskChatbotAboutTrack?: (prompt: string) => void;
  focusRequest?: VisualizerFocusRequest | null;
}

export const VisualizerTab: React.FC<VisualizerTabProps> = ({
  onNavigateToProcessing,
  onAskChatbotAboutTrack,
  focusRequest = null,
}) => {
  const [spatialMode, setSpatialMode] = useState<SpatialMode>(
    () => getUiPreferences().visualizerSpatialMode
  );
  const [colorLens, setColorLens] = useState<ColorLensMode>(
    () => getUiPreferences().visualizerDefaultColorLens
  );
  const [fourthDimMetric, setFourthDimMetric] = useState<string>("bpm");
  const [fourthDimColormap, setFourthDimColormap] = useState<ColormapName>("viridis");
  const [lyricThemeFilterId, setLyricThemeFilterId] = useState<number | null>(null);
  const [macroGenreFilterId, setMacroGenreFilterId] = useState<number | null>(null);
  const [sizeByPlaycount, setSizeByPlaycount] = useState<boolean>(false);
  const [listeningFilter, setListeningFilter] = useState<ListeningFilterMode>("all");

  const [axisX, setAxisX] = useState<string>("bpm");
  const [axisY, setAxisY] = useState<string>("spectral_centroid_mean");
  const [axisZ, setAxisZ] = useState<string>("lufs_integrated_approx");
  const [demoCount, setDemoCount] = useState<number>(30000);

  const [projectionData, setProjectionData] = useState<ProjectionResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [isComputingOnFly, setIsComputingOnFly] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // Auto-esconder mensaje de error tras 7s para no bloquear la visualización
  useEffect(() => {
    if (error) {
      const timer = setTimeout(() => {
        setError(null);
      }, 7000);
      return () => clearTimeout(timer);
    }
  }, [error]);

  // Sanitización de métricas en caso de que persistieran valores excluidos
  useEffect(() => {
    const { baseKey: bx } = decomposeMetricKey(axisX);
    if (EXCLUDED_AXIS_METRICS.has(bx)) setAxisX("bpm");

    const { baseKey: by } = decomposeMetricKey(axisY);
    if (EXCLUDED_AXIS_METRICS.has(by)) setAxisY("spectral_centroid_mean");

    const { baseKey: bz } = decomposeMetricKey(axisZ);
    if (EXCLUDED_AXIS_METRICS.has(bz)) setAxisZ("lufs_integrated_approx");

    const { baseKey: b4 } = decomposeMetricKey(fourthDimMetric);
    if (EXCLUDED_AXIS_METRICS.has(b4)) setFourthDimMetric("bpm");
  }, []);

  // Caché cliente de metadatos base y coordenadas proyectadas para cambio en 0 ms
  const baseNodesRef = useRef<TrackSummaryNode[]>([]);
  const baseMetaRef = useRef<{
    isDemo: boolean;
    totalPoints: number;
    deepTracksCount: number;
    embeddingDim: number;
    availableMetrics: string[];
  } | null>(null);
  const coordCacheRef = useRef<Map<string, number[][]>>(new Map());
  const requestSeqRef = useRef<number>(0);
  const selectSeqRef = useRef<number>(0);

  const [selectedNode, setSelectedNode] = useState<TrackSummaryNode | null>(null);
  const [trackDetail, setTrackDetail] = useState<TrackDetailResponse | null>(null);
  const [loadingDetail, setLoadingDetail] = useState<boolean>(false);
  const [similarityData, setSimilarityData] = useState<TrackSimilarityResponse | null>(null);
  const [loadingSimilarity, setLoadingSimilarity] = useState<boolean>(false);
  const [locateTargetNode, setLocateTargetNode] = useState<TrackSummaryNode | null>(null);

  // Estados del Buscador de Canciones y Aislamiento 3D
  const searchInputRef = useRef<HTMLInputElement>(null);
  const [searchFilterActive, setSearchFilterActive] = useState<boolean>(false);
  const [searchMatchingIds, setSearchMatchingIds] = useState<Set<number> | null>(null);
  const [searchHideNonMatches, setSearchHideNonMatches] = useState<boolean>(false);

  // Escuchar reset de cámara global (atajo R)
  useEffect(() => {
    const onReset = () => {
      setSelectedNode(null);
      setTrackDetail(null);
      setSimilarityData(null);
      setLocateTargetNode(null);
      setActiveConstellationId(null);
      setFlyTargetConstellation(null);
    };
    window.addEventListener("sonic-visualizer-reset-camera", onReset);
    return () => window.removeEventListener("sonic-visualizer-reset-camera", onReset);
  }, []);

  // Responder a saltos externos desde Ctrl+K o Auditor de Duplicados (#51)
  const handledFocusNonceRef = useRef<number | null>(null);
  useEffect(() => {
    if (!focusRequest || !projectionData?.nodes?.length) return;
    if (handledFocusNonceRef.current === focusRequest.nonce) return;
    handledFocusNonceRef.current = focusRequest.nonce;

    const idSet = new Set(focusRequest.trackIds);
    const primaryId = focusRequest.primaryTrackId ?? focusRequest.trackIds[0];
    if (focusRequest.trackIds.length > 1) {
      setSearchFilterActive(true);
      setSearchMatchingIds(idSet);
    } else {
      setSearchFilterActive(false);
      setSearchMatchingIds(null);
    }
    const node = projectionData.nodes.find((n) => n.id === primaryId);
    if (node) {
      void handleSelectTrack(node);
      setLocateTargetNode({ ...node });
    }
  }, [focusRequest, projectionData?.nodes]);

  const handleSearchFilterChange = useCallback((active: boolean, matchingIds: Set<number> | null) => {
    setSearchFilterActive(active);
    setSearchMatchingIds(matchingIds);
  }, []);

  // Estados de la Esfera 3D y Aislamiento de Proximidad
  const [sphereActive, setSphereActive] = useState<boolean>(false);
  const [sphereMode, setSphereMode] = useState<SphereFilterMode>("visual");
  const [sphereRadius, setSphereRadius] = useState<number>(18.0);
  const [acousticThreshold, setAcousticThreshold] = useState<number>(0.35);

  // Estados de Constelaciones Sonoras (HDBSCAN + 3D Visual, activas por defecto al abrir la pestaña)
  const [constellationsEnabled, setConstellationsEnabled] = useState<boolean>(
    () => getUiPreferences().visualizerConstellationsEnabled
  );
  const [isConstellationPanelOpen, setIsConstellationPanelOpen] = useState<boolean>(false);
  const [isMobileDeckExpanded, setIsMobileDeckExpanded] = useState<boolean>(false);
  const [minClusterSize, setMinClusterSize] = useState<number>(35);
  const [assignNoise, setAssignNoise] = useState<boolean>(false);
  const [showConstellationHulls, setShowConstellationHulls] = useState<boolean>(true);
  const [showConstellationMst, setShowConstellationMst] = useState<boolean>(true);
  const [showConstellationLabels, setShowConstellationLabels] = useState<boolean>(true);
  const [constellationLabelsHoverOnly, setConstellationLabelsHoverOnly] = useState<boolean>(true);
  const [hoveredConstellationId, setHoveredConstellationId] = useState<number | null>(null);
  const [constellationData, setConstellationData] = useState<ConstellationResponse | null>(null);
  const [loadingConstellations, setLoadingConstellations] = useState<boolean>(false);
  const [activeConstellationId, setActiveConstellationId] = useState<number | null>(null);
  const [flyTargetConstellation, setFlyTargetConstellation] =
    useState<ConstellationClusterSummary | null>(null);
  const constellationSeqRef = useRef<number>(0);

  const loadConstellations = useCallback(
    async (forceRefresh: boolean = false) => {
      if (!constellationsEnabled) return;
      const seq = ++constellationSeqRef.current;
      setLoadingConstellations(true);
      try {
        const res = await apiClient.fetchConstellations({
          algorithm: spatialMode,
          dimensions: DIMENSIONS,
          scaling: PROJECTION_SCALING,
          feature_space: FEATURE_SPACE,
          axis_x: axisX,
          axis_y: axisY,
          axis_z: axisZ,
          perplexity: 30,
          n_neighbors: 25,
          min_dist: 0.1,
          use_demo_if_empty: true,
          demo_count: demoCount,
          clustering_space: CLUSTERING_SPACE,
          clustering_method: CLUSTERING_METHOD,
          min_cluster_size: minClusterSize,
          n_clusters: 24,
          assign_noise: assignNoise,
          core_percentile: 85.0,
          force_refresh: forceRefresh,
          allow_compute: true,
        });
        if (seq !== constellationSeqRef.current) return;
        setConstellationData(res);
        setActiveConstellationId((prev) => {
          if (prev === null) return null;
          return res.clusters.some((c) => c.cluster_id === prev) ? prev : null;
        });
      } catch (err) {
        if (seq === constellationSeqRef.current) {
          console.error("Error al calcular constelaciones:", err);
        }
      } finally {
        if (seq === constellationSeqRef.current) {
          setLoadingConstellations(false);
        }
      }
    },
    [
      constellationsEnabled,
      spatialMode,
      axisX,
      axisY,
      axisZ,
      demoCount,
      minClusterSize,
      assignNoise,
    ]
  );

  useEffect(() => {
    if (constellationsEnabled) {
      loadConstellations(false);
    }
  }, [loadConstellations, constellationsEnabled]);

  const handleToggleConstellationPanel = () => {
    setIsConstellationPanelOpen((prev) => {
      const next = !prev;
      if (next && !constellationsEnabled) {
        setConstellationsEnabled(true);
      }
      return next;
    });
  };

  const handleSelectConstellation = (cluster: ConstellationClusterSummary | null) => {
    if (!cluster) {
      setActiveConstellationId(null);
      return;
    }
    setActiveConstellationId(cluster.cluster_id);
    setFlyTargetConstellation({ ...cluster });
  };

  const acousticDistances = useMemo(() => {
    if (!similarityData || !similarityData.distances || similarityData.distances.length === 0) {
      return null;
    }
    return new Float32Array(similarityData.distances);
  }, [similarityData]);

  // Estado del Modal de Guía Científica y Glosario
  const [isGuideOpen, setIsGuideOpen] = useState<boolean>(false);
  const [guideInitialTab, setGuideInitialTab] = useState<GuideTabId>("architecture");
  const [guideHighlightMetric, setGuideHighlightMetric] = useState<string | undefined>(undefined);

  const openGuideModal = (tab: GuideTabId, highlightMetricKey?: string) => {
    setGuideInitialTab(tab);
    setGuideHighlightMetric(highlightMetricKey);
    setIsGuideOpen(true);
  };

  // Estado de la Caché en Disco (para indicadores de proyecciones precalculadas)
  const [cacheStatus, setCacheStatus] = useState<PrecomputeStatusResponse | null>(null);

  const refreshCacheStatus = async () => {
    try {
      const status = await apiClient.fetchPrecomputeStatus();
      setCacheStatus(status);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    refreshCacheStatus();
  }, []);

  const isUmapCached = useMemo(() => {
    return cacheStatus?.matrix?.umap?.[PROJECTION_SCALING]?.[FEATURE_SPACE] ?? false;
  }, [cacheStatus]);

  const isCurrentComboCached = spatialMode === "manual" ? true : isUmapCached;

  const handleSpatialModeChange = (newMode: SpatialMode) => {
    updateUiPreference("visualizerSpatialMode", newMode);
    setSpatialMode(newMode);
  };

  const applyCachedCoordinates = (coords: number[][]) => {
    const base = baseNodesRef.current;
    const meta = baseMetaRef.current;
    if (!meta || base.length !== coords.length) return false;

    const updatedNodes: TrackSummaryNode[] = new Array(base.length);
    for (let i = 0; i < base.length; i++) {
      const c = coords[i];
      updatedNodes[i] = {
        ...base[i],
        x: c[0],
        y: c[1],
        z: c[2],
      };
    }

    setProjectionData({
      is_demo_data: meta.isDemo,
      total_points: meta.totalPoints,
      algorithm: spatialMode,
      dimensions: DIMENSIONS,
      scaling: PROJECTION_SCALING,
      feature_space: FEATURE_SPACE,
      deep_tracks_count: meta.deepTracksCount,
      embedding_dim: meta.embeddingDim,
      available_metrics: meta.availableMetrics,
      nodes: updatedNodes,
    });
    return true;
  };

  const loadProjection = async (forceRefresh: boolean = false, allowComputeOnFly: boolean = false) => {
    const meta = baseMetaRef.current;
    const axisKey = spatialMode === "manual" ? `${axisX}|${axisY}|${axisZ}` : "";
    const spaceKey = spatialMode === "manual" ? "dsp_only" : FEATURE_SPACE;
    const cacheKey = `${meta?.isDemo ? `demo:${demoCount}` : `real:${meta?.totalPoints ?? 0}`}|${spatialMode}|${PROJECTION_SCALING}|${spaceKey}|${axisKey}`;

    if (forceRefresh) {
      coordCacheRef.current.clear();
    } else if (meta && (!meta.isDemo || meta.totalPoints === demoCount)) {
      const cachedCoords = coordCacheRef.current.get(cacheKey);
      if (cachedCoords && applyCachedCoordinates(cachedCoords)) {
        return;
      }
    }

    const seq = ++requestSeqRef.current;
    if (allowComputeOnFly) {
      setIsComputingOnFly(true);
    }
    setLoading(true);
    setError(null);
    try {
      const canRequestCoordsOnly =
        !forceRefresh &&
        !allowComputeOnFly &&
        baseNodesRef.current.length > 0 &&
        meta !== null &&
        (!meta.isDemo || meta.totalPoints === demoCount);

      const res = await apiClient.fetchProjection({
        algorithm: spatialMode,
        dimensions: DIMENSIONS,
        scaling: PROJECTION_SCALING,
        feature_space: FEATURE_SPACE,
        axis_x: axisX,
        axis_y: axisY,
        axis_z: axisZ,
        perplexity: 30,
        n_neighbors: 25,
        min_dist: 0.1,
        use_demo_if_empty: true,
        demo_count: demoCount,
        coords_only: canRequestCoordsOnly,
        cached_count: canRequestCoordsOnly ? baseNodesRef.current.length : undefined,
        cached_is_demo: canRequestCoordsOnly ? meta?.isDemo : undefined,
        force_refresh: forceRefresh,
        allow_compute: allowComputeOnFly,
      });

      if (seq !== requestSeqRef.current) return;

      if (res.not_precomputed) {
        setProjectionData(res);
        setLoading(false);
        setIsComputingOnFly(false);
        return;
      }

      if (res.coords && res.coords.length === baseNodesRef.current.length && meta) {
        coordCacheRef.current.set(cacheKey, res.coords);
        applyCachedCoordinates(res.coords);
      } else {
        baseNodesRef.current = res.nodes;
        baseMetaRef.current = {
          isDemo: res.is_demo_data,
          totalPoints: res.total_points,
          deepTracksCount: res.deep_tracks_count ?? 0,
          embeddingDim: res.embedding_dim ?? 0,
          availableMetrics: res.available_metrics,
        };
        coordCacheRef.current.clear();

        const extractedCoords = res.nodes.map((n) => [n.x, n.y, n.z]);
        const newCacheKey = `${res.is_demo_data ? `demo:${demoCount}` : `real:${res.total_points}`}|${spatialMode}|${PROJECTION_SCALING}|${spaceKey}|${axisKey}`;
        coordCacheRef.current.set(newCacheKey, extractedCoords);

        setProjectionData({
          ...res,
          dimensions: DIMENSIONS,
        });
      }

      if (allowComputeOnFly) {
        refreshCacheStatus();
      }
    } catch (err: unknown) {
      if (seq === requestSeqRef.current) {
        setError(err instanceof Error ? err.message : "Error al calcular la proyección");
      }
    } finally {
      if (seq === requestSeqRef.current) {
        setLoading(false);
        setIsComputingOnFly(false);
      }
    }
  };

  useEffect(() => {
    loadProjection(false);
  }, [spatialMode, axisX, axisY, axisZ, demoCount]);

  const handleSelectTrack = async (node: TrackSummaryNode) => {
    setSelectedNode(node);
    setLoadingDetail(true);
    setLoadingSimilarity(true);

    const seq = ++selectSeqRef.current;
    const isDemo = projectionData?.is_demo_data ?? false;
    try {
      const [detailRes, simRes] = await Promise.allSettled([
        apiClient.fetchTrackDetail(node.id, isDemo),
        apiClient.fetchTrackSimilarity(
          node.id,
          FEATURE_SPACE,
          PROJECTION_SCALING,
          isDemo,
          demoCount
        ),
      ]);

      if (seq !== selectSeqRef.current) return;

      if (detailRes.status === "fulfilled") {
        setTrackDetail(detailRes.value);
      } else {
        setTrackDetail(null);
      }

      if (simRes.status === "fulfilled") {
        setSimilarityData(simRes.value);
      } else {
        setSimilarityData(null);
      }
    } finally {
      if (seq === selectSeqRef.current) {
        setLoadingDetail(false);
        setLoadingSimilarity(false);
      }
    }
  };

  const handleLocateTrack = (trackId: number) => {
    const target = projectionData?.nodes.find((n) => n.id === trackId);
    if (target) {
      setLocateTargetNode({ ...target });
      handleSelectTrack(target);
    }
  };

  const handleTrackRated = useCallback((trackId: number, newRating: number) => {
    const updateNode = (n: TrackSummaryNode): TrackSummaryNode => {
      if (n.id !== trackId) return n;
      const nextMetrics =
        n.metrics && "user_rating" in n.metrics
          ? { ...n.metrics, user_rating: newRating }
          : n.metrics;
      return { ...n, user_rating: newRating, metrics: nextMetrics };
    };

    if (baseNodesRef.current.length > 0) {
      baseNodesRef.current = baseNodesRef.current.map(updateNode);
    }
    setProjectionData((prev) =>
      prev ? { ...prev, nodes: prev.nodes.map(updateNode) } : prev
    );
    setSelectedNode((prev) => (prev && prev.id === trackId ? updateNode(prev) : prev));
    setTrackDetail((prev) => (prev && prev.id === trackId ? { ...prev, user_rating: newRating } : prev));
  }, []);

  const listeningStats = useMemo(() => {
    const nodes = projectionData?.nodes || [];
    let plex5 = 0;
    let plex4Plus = 0;
    let played = 0;
    let unplayed = 0;
    const positiveCounts: number[] = [];
    for (let i = 0; i < nodes.length; i++) {
      const plays = Math.max(0, nodes[i].user_play_count ?? 0);
      const rating = nodes[i].user_rating ?? 0;
      if (rating >= 4.9) plex5++;
      if (rating >= 4.0) plex4Plus++;
      if (plays > 0) {
        played++;
        positiveCounts.push(plays);
      } else {
        unplayed++;
      }
    }
    let topThreshold = 2;
    if (positiveCounts.length > 0) {
      positiveCounts.sort((a, b) => a - b);
      const p85 = positiveCounts[Math.floor((positiveCounts.length - 1) * 0.85)];
      topThreshold = Math.max(2, p85);
    }
    let top = 0;
    for (let i = 0; i < nodes.length; i++) {
      if ((nodes[i].user_play_count ?? 0) >= topThreshold) top++;
    }
    return { plex5, plex4Plus, played, unplayed, top, topThreshold };
  }, [projectionData?.nodes]);

  const listeningMatchingIds = useMemo(() => {
    if (listeningFilter === "all") return null;
    const nodes = projectionData?.nodes || [];
    const ids = new Set<number>();
    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      const plays = Math.max(0, n.user_play_count ?? 0);
      const rating = n.user_rating ?? 0;
      if (listeningFilter === "plex_5" && rating >= 4.9) ids.add(n.id);
      else if (listeningFilter === "plex_4plus" && rating >= 4.0) ids.add(n.id);
      else if (listeningFilter === "top" && plays >= listeningStats.topThreshold) ids.add(n.id);
      else if (listeningFilter === "played" && plays > 0) ids.add(n.id);
      else if (listeningFilter === "unplayed" && plays === 0) ids.add(n.id);
    }
    return ids;
  }, [listeningFilter, projectionData?.nodes, listeningStats.topThreshold]);

  const playcountSizeRange = useMemo<{ min: number; max: number } | null>(() => {
    const nodes = projectionData?.nodes;
    if (!nodes || nodes.length === 0) return null;
    let minPlays = Infinity;
    let maxPlays = -Infinity;
    let matched = 0;
    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      if (listeningMatchingIds && !listeningMatchingIds.has(n.id)) continue;
      const p = Math.max(0, n.user_play_count ?? 0);
      if (p < minPlays) minPlays = p;
      if (p > maxPlays) maxPlays = p;
      matched++;
    }
    if (matched === 0) return null;
    return { min: minPlays, max: maxPlays };
  }, [projectionData?.nodes, listeningMatchingIds]);

  const effectiveSearchMatchingIds = useMemo(() => {
    const sets: Set<number>[] = [];
    if (searchFilterActive && searchMatchingIds) {
      sets.push(searchMatchingIds);
    }
    if (listeningFilter !== "all" && listeningMatchingIds) {
      sets.push(listeningMatchingIds);
    }
    if (sets.length === 0) return null;
    if (sets.length === 1) return sets[0];
    const [first, ...rest] = sets;
    const inter = new Set<number>();
    for (const id of first) {
      if (rest.every((s) => s.has(id))) inter.add(id);
    }
    return inter;
  }, [
    searchFilterActive,
    searchMatchingIds,
    listeningFilter,
    listeningMatchingIds,
  ]);

  const effectiveSearchFilterActive =
    searchFilterActive ||
    listeningFilter !== "all";

  const colorByLyricTheme = colorLens === "lyric_theme";
  const colorByMacroGenre = colorLens === "macro_genre";
  const colorByConstellation = colorLens === "constellations";
  const isFourthDimensionActive = colorLens === "fourth_dimension";
  const isListeningHeatmapActive = colorLens === "listening_heatmap";

  const effectiveColorMetric = isListeningHeatmapActive
    ? "user_play_count"
    : isFourthDimensionActive
      ? fourthDimMetric
      : spatialMode === "manual"
        ? axisY
        : "bpm";
  const effectiveColormap: ColormapName = isListeningHeatmapActive
    ? "inferno"
    : isFourthDimensionActive
      ? fourthDimColormap
      : "viridis";
  const effectiveColorScaling: ScalingType =
    isListeningHeatmapActive ||
    (isFourthDimensionActive && fourthDimMetric === "user_play_count")
      ? "logarithmic"
      : PROJECTION_SCALING;

  const fourthDimRange = useMemo(
    () =>
      computeColorRange(
        effectiveColorMetric,
        effectiveColorScaling,
        projectionData?.nodes || []
      ),
    [effectiveColorMetric, effectiveColorScaling, projectionData?.nodes]
  );

  const handleSelectColorLens = (lens: ColorLensMode) => {
    setColorLens(lens);
    if (lens === "constellations") {
      setConstellationsEnabled(true);
    } else {
      setConstellationsEnabled(false);
      setIsConstellationPanelOpen(false);
    }
    if (lens !== "lyric_theme") {
      setLyricThemeFilterId(null);
    }
    if (lens !== "macro_genre") {
      setMacroGenreFilterId(null);
    }
  };

  const activeAccentHex = useMemo(() => {
    if (colorLens === "constellations") {
      const activeCluster = constellationData?.clusters.find(
        (c) => c.cluster_id === activeConstellationId
      );
      return activeCluster?.color || "#a855f7";
    }
    if (colorLens === "fourth_dimension") return "#2dd4bf";
    if (colorLens === "macro_genre") {
      const mg = CANONICAL_MACRO_GENRES.find((m) => m.id === macroGenreFilterId);
      return mg?.color_hex || "#38bdf8";
    }
    if (colorLens === "lyric_theme") {
      const lt = CANONICAL_LYRIC_THEMES.find((t) => t.id === lyricThemeFilterId);
      return lt?.color_hex || "#f472b6";
    }
    return "#f97316";
  }, [
    colorLens,
    constellationData,
    activeConstellationId,
    macroGenreFilterId,
    lyricThemeFilterId,
  ]);

  const vtsThemeStyle = useMemo(
    () =>
      ({
        "--vts-accent": activeAccentHex,
        "--vts-border": hexToRgba(activeAccentHex, 0.3),
        "--vts-border-strong": hexToRgba(activeAccentHex, 0.56),
        "--vts-glow-soft": hexToRgba(activeAccentHex, 0.12),
        "--vts-glow-med": hexToRgba(activeAccentHex, 0.22),
      }) as React.CSSProperties,
    [activeAccentHex]
  );

  const heroArtworkTrackId = useMemo(() => {
    if (projectionData?.is_demo_data) return null;
    if (selectedNode?.id) return selectedNode.id;
    const nodes = projectionData?.nodes;
    if (!nodes || nodes.length === 0) return null;
    let bestId: number | null = nodes[0].id;
    let bestPlays = -1;
    const limit = Math.min(nodes.length, 400);
    for (let i = 0; i < limit; i++) {
      const plays = nodes[i].user_play_count ?? 0;
      if (plays > bestPlays) {
        bestPlays = plays;
        bestId = nodes[i].id;
      }
    }
    return bestId;
  }, [selectedNode?.id, projectionData]);

  const activeLensLabel = useMemo(() => {
    if (colorLens === "constellations") {
      const activeCluster = constellationData?.clusters.find(
        (c) => c.cluster_id === activeConstellationId
      );
      return activeCluster
        ? `Constelación: ${activeCluster.short_label || activeCluster.name}`
        : `Constelaciones HDBSCAN (${constellationData?.clusters.length ?? 0})`;
    }
    if (colorLens === "fourth_dimension") {
      return `4ª Dimensión: ${getMetricLabel(effectiveColorMetric)}`;
    }
    if (colorLens === "macro_genre") {
      const mg = CANONICAL_MACRO_GENRES.find((m) => m.id === macroGenreFilterId);
      return mg ? `Macro-Género: ${mg.name}` : "16 Macro-Géneros IA";
    }
    if (colorLens === "lyric_theme") {
      const lt = CANONICAL_LYRIC_THEMES.find((t) => t.id === lyricThemeFilterId);
      return lt ? `Tema Lírico: ${lt.name}` : "19 Macro-Temas Líricos";
    }
    return "Heatmap Escuchas Last.fm";
  }, [
    colorLens,
    constellationData,
    activeConstellationId,
    effectiveColorMetric,
    macroGenreFilterId,
    lyricThemeFilterId,
  ]);

  const lyricThemeCounts = useMemo(() => {
    const counts = new Map<number, number>();
    const nodes = projectionData?.nodes || [];
    for (let i = 0; i < nodes.length; i++) {
      const tid = nodes[i].lyric_macro_theme_id ?? 0;
      if (tid > 0) counts.set(tid, (counts.get(tid) ?? 0) + 1);
    }
    return counts;
  }, [projectionData?.nodes]);

  const macroGenreCounts = useMemo(() => {
    const counts = new Map<number, number>();
    const nodes = projectionData?.nodes || [];
    for (let i = 0; i < nodes.length; i++) {
      const gid = nodes[i].macro_genre_id ?? 0;
      if (gid > 0) counts.set(gid, (counts.get(gid) ?? 0) + 1);
    }
    return counts;
  }, [projectionData?.nodes]);

  const handleSelectRandomTrack = () => {
    const nodes = projectionData?.nodes;
    if (!nodes || nodes.length === 0) return;

    // Si hay un filtro de búsqueda activo con coincidencias, elegir preferiblemente entre ellas
    let candidates = nodes;
    if (searchFilterActive && searchMatchingIds && searchMatchingIds.size > 0) {
      const filtered = nodes.filter((n) => searchMatchingIds.has(n.id));
      if (filtered.length > 0) {
        candidates = filtered;
      }
    }

    // Evitar seleccionar exactamente la misma si hay más de una opción
    let randomIndex = Math.floor(Math.random() * candidates.length);
    if (candidates.length > 1 && selectedNode && candidates[randomIndex].id === selectedNode.id) {
      randomIndex = (randomIndex + 1) % candidates.length;
    }

    const randomNode = candidates[randomIndex];
    setLocateTargetNode({ ...randomNode });
    handleSelectTrack(randomNode);
  };

  const availableMetrics = projectionData?.available_metrics || [
    "bpm",
    "duration_sec",
    "rms_energy_mean",
    "dynamic_range_db",
    "spectral_centroid_mean",
    "spectral_rolloff_mean",
    "zero_crossing_rate_mean",
    "harmonic_ratio",
    "percussive_ratio",
  ];

  const activePresetId = useMemo(
    () => getActivePresetId(axisX, axisY, axisZ, DIMENSIONS),
    [axisX, axisY, axisZ]
  );

  const handleApplyPreset = useCallback((preset: ManualAxesPreset) => {
    const rx = resolvePresetAxisKey(preset.x, availableMetrics);
    const ry = resolvePresetAxisKey(preset.y, availableMetrics);
    const rz = resolvePresetAxisKey(preset.z, availableMetrics);

    setAxisX(rx);
    setAxisY(ry);
    setAxisZ(rz);

    if (spatialMode !== "manual") {
      handleSpatialModeChange("manual");
    }
    setIsGuideOpen(false);
  }, [availableMetrics, spatialMode]);

  return (
    <div className="visualizer-layout vts-soul-theme" style={vtsThemeStyle}>
      {/* Cabecera & Controles Atmosféricos "Alma Musical" */}
      <div className={`vts-top-deck${isMobileDeckExpanded ? " is-mobile-expanded" : ""}`}>
        <div className="vts-bg-layer">
          {heroArtworkTrackId && (
            <BackdropArt trackId={heroArtworkTrackId} className="vts-bg-art" />
          )}
          <div className="vts-bg-scrim vts-hero-scrim" />
        </div>
        <div className="vts-accent-bar" />

        {/* Fila 1: Hero compacto + KPIs + Acciones rápidas */}
        <div className="vts-deck-header">
          <div className="vts-hero-title-wrap">
            <div className="vts-hero-icon" aria-hidden="true">
              <Orbit size={18} />
            </div>
            <div className="vts-hero-title-text">
              <div className="vts-hero-heading-row">
                <h2>Constelaciones &amp; Mapa Acústico 3D</h2>
                <span className="vts-active-pill">
                  <span
                    className="vts-dot-sm"
                    style={{
                      backgroundColor: activeAccentHex,
                      boxShadow: `0 0 8px ${activeAccentHex}`,
                    }}
                  />
                  <span>{activeLensLabel}</span>
                </span>
                {projectionData?.is_demo_data ? (
                  <>
                    <span className="vts-kpi-pill">
                      Demo sintética: <strong>{projectionData.total_points.toLocaleString("es-ES")}</strong>
                    </span>
                    <select
                      className="ctrl-select-sm"
                      value={demoCount}
                      onChange={(e) => setDemoCount(Number(e.target.value))}
                    >
                      <option value={5000}>Demo: 5.000 puntos</option>
                      <option value={15000}>Demo: 15.000 puntos</option>
                      <option value={30000}>Demo: 30.000 puntos</option>
                    </select>
                  </>
                ) : (
                  <>
                    <span className="vts-kpi-pill">
                      Librería: <strong>{(projectionData?.total_points || 0).toLocaleString("es-ES")} pistas</strong>
                    </span>
                    {(projectionData?.deep_tracks_count ?? 0) > 0 && (
                      <span className="vts-kpi-pill">
                        Ultra-Híbrido IA: <strong>{(projectionData?.deep_tracks_count || 0).toLocaleString("es-ES")}</strong>
                      </span>
                    )}
                    {isCurrentComboCached && spatialMode !== "manual" && (
                      <span className="cache-instant-badge" title="UMAP 3D Ultra-Híbrido está en disco y carga en 0 ms">
                        <Zap size={11} /> 0 ms en caché
                      </span>
                    )}
                  </>
                )}
              </div>
            </div>
          </div>

          <div className="vts-deck-actions">
            <button
              type="button"
              className={`btn-secondary vts-mobile-controls-toggle${isMobileDeckExpanded ? " is-open" : ""}`}
              onClick={() => setIsMobileDeckExpanded((prev) => !prev)}
              aria-expanded={isMobileDeckExpanded}
              aria-label={isMobileDeckExpanded ? "Ocultar controles y filtros" : "Mostrar controles y filtros"}
            >
              <Sliders size={14} />
              <span>{isMobileDeckExpanded ? "Ocultar" : "Filtros"}</span>
            </button>

            <button
              type="button"
              className="btn-secondary btn-random-track"
              onClick={handleSelectRandomTrack}
              disabled={!projectionData || projectionData.nodes.length === 0}
              title="Seleccionar una canción aleatoria en el mapa (con animación y detalles)"
            >
              <Dices size={14} />
              <span>Canción Aleatoria</span>
            </button>

            <button
              type="button"
              className="btn-secondary"
              onClick={() => openGuideModal(spatialMode === "manual" ? "manual_axes" : "architecture")}
              title="Guía unificada: UMAP, Espacio Ultra-Híbrido, Constelaciones y Ejes Manuales"
            >
              <HelpCircle size={14} />
              <span>Guía &amp; Glosario</span>
            </button>

            <button
              type="button"
              className="btn-secondary"
              onClick={() => loadProjection(true)}
              disabled={loading}
              title="Refrescar vista cargando los datos más recientes en caché"
            >
              <RefreshCw size={14} className={loading ? "spin" : ""} />
              <span>{loading ? "Cargando..." : "Refrescar"}</span>
            </button>
          </div>
        </div>

        {/* Fila 2: Barra de controles principales (colapsable en móvil) */}
        <div className="vts-deck-collapsible">
        <div className="visualizer-toolbar">
          {/* Buscador de Canciones */}
          <div className="toolbar-group toolbar-group-search">
            <label className="ctrl-label" title="Busca canciones por título, artista, álbum o género (Ctrl+K)">
              <Search size={13} /> Buscador de Canciones
            </label>
            <TrackSearchBar
              nodes={projectionData?.nodes || []}
              selectedTrackId={selectedNode?.id ?? null}
              onSelectTrack={handleSelectTrack}
              onLocateTrack={handleLocateTrack}
              isFilterActive={searchFilterActive}
              onToggleFilter={() => setSearchFilterActive((prev) => !prev)}
              hideNonMatches={searchHideNonMatches}
              onToggleHideNonMatches={() => setSearchHideNonMatches((prev) => !prev)}
              onSearchFilterChange={handleSearchFilterChange}
              inputRef={searchInputRef}
            />
          </div>

          <div className="toolbar-group">
            <label className="ctrl-label">
              <Compass size={13} /> Mapa Espacial
            </label>
            <div className="segmented-control">
              <button
                type="button"
                className={spatialMode === "umap" ? "seg-btn active" : "seg-btn"}
                onClick={() => handleSpatialModeChange("umap")}
                title={
                  isUmapCached
                    ? "Mapa topológico UMAP 3D (Ultra-Híbrido) listo en disco (0 ms)"
                    : "Mapa topológico UMAP 3D (Espacio Ultra-Híbrido)"
                }
              >
                <Sparkles size={13} />
                <span>Constelaciones IA (UMAP)</span>
                {isUmapCached && (
                  <span className="seg-cached-lightning" title="Listo en disco (0 ms)">⚡</span>
                )}
              </button>
              <button
                type="button"
                className={spatialMode === "manual" ? "seg-btn active" : "seg-btn"}
                onClick={() => handleSpatialModeChange("manual")}
                title="Proyección directa sobre métricas acústicas elegidas en los ejes X, Y, Z"
              >
                <SlidersHorizontal size={13} />
                <span>Ejes Manuales</span>
              </button>
            </div>
          </div>

          {/* Lentes de Color Musicales (0 ms en GPU) */}
          <div className="toolbar-group">
            <label className="ctrl-label">
              <Palette size={13} /> Lente Visual
            </label>
            <div className="segmented-control">
              <button
                type="button"
                className={colorLens === "constellations" ? "seg-btn active" : "seg-btn"}
                onClick={() => handleSelectColorLens("constellations")}
                title="Colorear por constelaciones sonoras (HDBSCAN 3D Visual)"
              >
                <Sparkles size={13} />
                <span>Constelaciones</span>
              </button>
              <button
                type="button"
                className={colorLens === "fourth_dimension" ? "seg-btn active" : "seg-btn"}
                onClick={() => handleSelectColorLens("fourth_dimension")}
                title="Vista continua 4ª Dimensión: colorea todas las pistas según la variable musical que elijas (BPM, Duración, Scrobbles, etc.)"
              >
                <Sliders size={13} />
                <span>4ª Dimensión</span>
              </button>
              <button
                type="button"
                className={colorLens === "macro_genre" ? "seg-btn active" : "seg-btn"}
                onClick={() => handleSelectColorLens("macro_genre")}
                title="Colorear y filtrar según los 16 Macro-Géneros normalizados por LM Studio"
              >
                <Palette size={13} />
                <span>Macro-Géneros</span>
              </button>
              <button
                type="button"
                className={colorLens === "lyric_theme" ? "seg-btn active" : "seg-btn"}
                onClick={() => handleSelectColorLens("lyric_theme")}
                title="Colorear y filtrar según los 19 Macro-Temas Líricos extraídos por IA"
              >
                <Tag size={13} />
                <span>Temas Líricos</span>
              </button>
              <button
                type="button"
                className={colorLens === "listening_heatmap" ? "seg-btn active" : "seg-btn"}
                onClick={() => handleSelectColorLens("listening_heatmap")}
                title="Teñir la nube como mapa de calor según tus escuchas en Last.fm"
              >
                <Flame size={13} />
                <span>Heatmap Escuchas</span>
              </button>
            </div>
          </div>

          <button
            type="button"
            className={`btn-secondary ${sizeByPlaycount ? "btn-active-accent" : ""}`}
            onClick={() => setSizeByPlaycount((v) => !v)}
            title={
              sizeByPlaycount && playcountSizeRange
                ? `Escalar el tamaño de cada estrella de forma logarítmica log(1 + scrobbles) según tus escuchas en Last.fm. Rango activo: ${playcountSizeRange.min.toLocaleString("es-ES")}–${playcountSizeRange.max.toLocaleString("es-ES")} escuchas`
                : "Escalar el tamaño de cada estrella de forma logarítmica log(1 + scrobbles) según tus escuchas en Last.fm"
            }
          >
            <Sparkles size={14} />
            <span>{sizeByPlaycount ? "Tamaño Escuchas ON" : "Tamaño Escuchas"}</span>
          </button>

          <div className="toolbar-group">
            <label className="ctrl-label" title="Filtrar por estrellas de Plex (5★ / 4★+) y actividad de escucha en Last.fm">
              <Star size={13} /> Plex &amp; Escuchas
            </label>
            <div className="segmented-control">
              {(
                [
                  { id: "all", label: "Todas", count: null },
                  { id: "plex_5", label: "⭐ 5★", count: listeningStats.plex5 },
                  { id: "plex_4plus", label: "🌟 4★+", count: listeningStats.plex4Plus },
                  { id: "top", label: "🔥 Top", count: listeningStats.top },
                  { id: "played", label: "▶️ Escuchadas", count: listeningStats.played },
                  { id: "unplayed", label: "💎 Olvidadas", count: listeningStats.unplayed },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={listeningFilter === opt.id ? "seg-btn active" : "seg-btn"}
                  disabled={opt.id !== "all" && (opt.count ?? 0) === 0}
                  onClick={() =>
                    setListeningFilter((prev) =>
                      prev === opt.id && opt.id !== "all" ? "all" : opt.id
                    )
                  }
                  title={
                    opt.id === "all"
                      ? "Mostrar todas las canciones"
                      : `${opt.label}: ${(opt.count ?? 0).toLocaleString("es-ES")} pistas`
                  }
                >
                  <span>
                    {opt.label}
                    {opt.count !== null ? ` (${opt.count})` : ""}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Selectores de Ejes Manuales cuando el modo manual está activo */}
        {spatialMode === "manual" && (
          <div className="vts-contextual-row">
            <div className="toolbar-group manual-axes-group">
              <div className="manual-axes-col manual-axes-preset-col">
                <div className="toolbar-group-header">
                  <label className="ctrl-label" title="Tríadas recomendadas con alta correlación sinérgica">
                    <Sparkles size={12} /> Presets 3D
                  </label>
                </div>
                <div className="manual-axes-preset-picker">
                  <select
                    className="ctrl-select ctrl-select-preset"
                    value={activePresetId || "custom"}
                    onChange={(e) => {
                      const found = MANUAL_AXES_PRESETS.find((p) => p.id === e.target.value);
                      if (found) handleApplyPreset(found);
                    }}
                    title="Selecciona una tríada recomendada para los 3 ejes"
                  >
                    <option value="custom" disabled={!activePresetId}>
                      {activePresetId ? "Personalizado..." : "⚙️ Personalizado"}
                    </option>
                    {MANUAL_AXES_PRESETS.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.letter}: {p.name}
                      </option>
                    ))}
                  </select>
                  <div className="preset-quick-chips">
                    {MANUAL_AXES_PRESETS.map((p) => {
                      const isChipActive = activePresetId === p.id;
                      return (
                        <button
                          key={p.id}
                          type="button"
                          className={`preset-chip-btn ${isChipActive ? "active" : ""}`}
                          onClick={() => handleApplyPreset(p)}
                          title={`${p.letter}: ${p.name}\nX: ${p.xLabel} · Y: ${p.yLabel} · Z: ${p.zLabel}\n${p.description}`}
                        >
                          {p.letter}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>

              <div className="manual-axes-col">
                <div className="toolbar-group-header">
                  <label className="ctrl-label">Eje X</label>
                  <button
                    type="button"
                    className="btn-info-micro"
                    onClick={() => openGuideModal("manual_axes", axisX)}
                    title="Ver explicación de esta métrica en el glosario"
                  >
                    <HelpCircle size={12} />
                  </button>
                </div>
                <AxisMetricControl
                  value={axisX}
                  onChange={setAxisX}
                  availableMetrics={availableMetrics}
                />
              </div>

              <div className="manual-axes-col">
                <div className="toolbar-group-header">
                  <label className="ctrl-label">Eje Y</label>
                  <button
                    type="button"
                    className="btn-info-micro"
                    onClick={() => openGuideModal("manual_axes", axisY)}
                    title="Ver explicación de esta métrica en el glosario"
                  >
                    <HelpCircle size={12} />
                  </button>
                </div>
                <AxisMetricControl
                  value={axisY}
                  onChange={setAxisY}
                  availableMetrics={availableMetrics}
                />
              </div>

              <div className="manual-axes-col">
                <div className="toolbar-group-header">
                  <label className="ctrl-label">Eje Z</label>
                  <button
                    type="button"
                    className="btn-info-micro"
                    onClick={() => openGuideModal("manual_axes", axisZ)}
                    title="Ver explicación de esta métrica en el glosario"
                  >
                    <HelpCircle size={12} />
                  </button>
                </div>
                <AxisMetricControl
                  value={axisZ}
                  onChange={setAxisZ}
                  availableMetrics={availableMetrics}
                />
              </div>

              <div className="manual-axes-glossary-btn-col">
                <button
                  type="button"
                  className="btn-glossary-action"
                  onClick={() => openGuideModal("manual_axes")}
                  title="Abrir Glosario completo de Métricas"
                >
                  <HelpCircle size={14} />
                  <span>Glosario Ejes</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Barra Contextual de 4ª Dimensión o Heatmap */}
        {(isFourthDimensionActive || isListeningHeatmapActive) && (
          <div className="vts-fourth-dim-bar">
            {isFourthDimensionActive && (
              <>
                <div className="vts-4d-ctrl">
                  <div className="toolbar-group-header">
                    <label className="ctrl-label">
                      <Sliders size={12} /> Qué indica el Color (4ª Dimensión)
                    </label>
                    <button
                      type="button"
                      className="btn-info-micro"
                      onClick={() => openGuideModal("manual_axes", fourthDimMetric)}
                      title="Ver explicación de esta métrica en el glosario"
                    >
                      <HelpCircle size={12} />
                    </button>
                  </div>
                  <AxisMetricControl
                    value={fourthDimMetric}
                    onChange={setFourthDimMetric}
                    availableMetrics={availableMetrics}
                  />
                </div>

                <div className="vts-4d-ctrl">
                  <label className="ctrl-label">
                    <Palette size={12} /> Paleta
                  </label>
                  <select
                    className="ctrl-select"
                    value={fourthDimColormap}
                    onChange={(e) => setFourthDimColormap(e.target.value as ColormapName)}
                  >
                    {COLORMAP_OPTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id} title={opt.description}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
              </>
            )}

            <div className="vts-colorbar-legend">
              <div className="vts-colorbar-meta">
                <span className="vts-colorbar-title">{fourthDimRange.name}</span>
                <span className="vts-colorbar-note">{fourthDimRange.scalingNote}</span>
              </div>
              <div className="vts-colorbar-scale-row">
                <span className="vts-colorbar-bound">{fourthDimRange.minFormatted}</span>
                <div
                  className="vts-colorbar-strip"
                  style={{ background: getColormapCssGradient(effectiveColormap) }}
                />
                <span className="vts-colorbar-bound">{fourthDimRange.maxFormatted}</span>
              </div>
            </div>
          </div>
        )}

        {(colorByLyricTheme || lyricThemeFilterId !== null) && (
          <div className="lyric-theme-legend-bar">
            <span className="legend-bar-title">Macro-Temas Líricos:</span>
            <div className="legend-pills-scroll">
              {CANONICAL_LYRIC_THEMES.map((theme) => {
                const cnt = lyricThemeCounts.get(theme.id) ?? 0;
                const isSelected = lyricThemeFilterId === theme.id;
                return (
                  <button
                    key={theme.id}
                    type="button"
                    className={`lyric-legend-pill ${isSelected ? "active" : ""}`}
                    style={{
                      borderColor: isSelected ? theme.color_hex : undefined,
                    }}
                    onClick={() =>
                      setLyricThemeFilterId((prev) => (prev === theme.id ? null : theme.id))
                    }
                    title={`${theme.description} — Clic para aislar`}
                  >
                    <span className="legend-dot" style={{ backgroundColor: theme.color_hex }} />
                    <span>{theme.name}</span>
                    {cnt > 0 && <span className="legend-count">{cnt}</span>}
                  </button>
                );
              })}
              {lyricThemeFilterId !== null && (
                <button
                  type="button"
                  className="lyric-legend-clear"
                  onClick={() => setLyricThemeFilterId(null)}
                >
                  Ver todos
                </button>
              )}
            </div>
          </div>
        )}

        {(colorByMacroGenre || macroGenreFilterId !== null) && (
          <div className="lyric-theme-legend-bar">
            <span className="legend-bar-title">Macro-Géneros IA:</span>
            <div className="legend-pills-scroll">
              {CANONICAL_MACRO_GENRES.map((mg) => {
                const cnt = macroGenreCounts.get(mg.id) ?? 0;
                const isSelected = macroGenreFilterId === mg.id;
                return (
                  <button
                    key={mg.id}
                    type="button"
                    className={`lyric-legend-pill ${isSelected ? "active" : ""}`}
                    style={{
                      borderColor: isSelected ? mg.color_hex : undefined,
                    }}
                    onClick={() =>
                      setMacroGenreFilterId((prev) => (prev === mg.id ? null : mg.id))
                    }
                    title={`${mg.description} — Clic para aislar`}
                  >
                    <span className="legend-dot" style={{ backgroundColor: mg.color_hex }} />
                    <span>{mg.name}</span>
                    {cnt > 0 && <span className="legend-count">{cnt}</span>}
                  </button>
                );
              })}
              {macroGenreFilterId !== null && (
                <button
                  type="button"
                  className="lyric-legend-clear"
                  onClick={() => setMacroGenreFilterId(null)}
                >
                  Ver todos
                </button>
              )}
            </div>
          </div>
        )}
        </div>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <button
            type="button"
            className="error-banner-close"
            onClick={() => setError(null)}
            title="Cerrar aviso"
            aria-label="Cerrar aviso de error"
          >
            ×
          </button>
        </div>
      )}

      {/* Área principal: Canvas 3D + Panel de Inspección retráctil */}
      <div className="visualizer-workspace">
        {loading && (
          <div className="projection-loading-overlay">
            <div className="projection-loading-card">
              <div className="projection-spinner" />
              <div className="projection-loading-title">
                {isComputingOnFly
                  ? `Calculando mapa ${spatialMode.toUpperCase()} 3D y guardando en disco...`
                  : "Cargando mapa de constelaciones..."}
              </div>
            </div>
          </div>
        )}

        {projectionData?.not_precomputed && !loading && (
          <div className="not-precomputed-overlay">
            <div className="not-precomputed-card">
              <div className="not-precomputed-icon">
                <AlertCircle size={30} className="text-amber" />
              </div>
              <h3>Visualización no preprocesada</h3>
              <p className="not-precomputed-main-text">
                El mapa <strong>UMAP 3D (Ultra-Híbrido · Robusto)</strong> aún no ha sido
                precalculado en el disco.
              </p>
              <p className="not-precomputed-sub">
                Para garantizar 120 FPS y una experiencia instantánea sin esperas, los cálculos y constelaciones se generan en Procesamiento de Biblioteca.
              </p>
              <div className="not-precomputed-actions">
                <button
                  type="button"
                  className="btn-compute-on-fly"
                  onClick={() => loadProjection(false, true)}
                  disabled={loading}
                >
                  <Zap size={18} />
                  <span>Calcular y guardar este mapa ahora</span>
                </button>
                {onNavigateToProcessing && (
                  <button
                    type="button"
                    className="btn-go-to-processing"
                    onClick={onNavigateToProcessing}
                  >
                    <Activity size={18} />
                    <span>Ir a Procesamiento de Biblioteca</span>
                  </button>
                )}
              </div>
            </div>
          </div>
        )}
        <PointCloudCanvas
          nodes={projectionData?.nodes || []}
          dimensions={DIMENSIONS}
          algorithm={spatialMode}
          axisX={axisX}
          axisY={axisY}
          axisZ={axisZ}
          cameraProjection={CAMERA_PROJECTION}
          colorMetric={effectiveColorMetric}
          colormap={effectiveColormap}
          scaling={PROJECTION_SCALING}
          colorScaling={effectiveColorScaling}
          pointSize={POINT_SIZE}
          selectedTrackId={selectedNode?.id ?? null}
          onSelectTrack={handleSelectTrack}
          sphereActive={sphereActive}
          sphereMode={sphereMode}
          sphereRadius={sphereRadius}
          acousticThreshold={acousticThreshold}
          acousticDistances={acousticDistances}
          onToggleSphere={() => setSphereActive((prev) => !prev)}
          onChangeSphereMode={(m) => setSphereMode(m)}
          onChangeSphereRadius={(r) => setSphereRadius(r)}
          onChangeAcousticThreshold={(t) => setAcousticThreshold(t)}
          locateTargetNode={locateTargetNode}
          searchFilterActive={effectiveSearchFilterActive}
          searchMatchingIds={effectiveSearchMatchingIds}
          searchHideNonMatches={searchHideNonMatches}
          colorByLyricTheme={colorByLyricTheme}
          lyricThemeFilterId={lyricThemeFilterId}
          colorByMacroGenre={colorByMacroGenre}
          macroGenreFilterId={macroGenreFilterId}
          sizeByPlaycount={sizeByPlaycount}
          playcountSizeRange={playcountSizeRange}
          onOpenSearch={() => searchInputRef.current?.focus()}
          constellationsEnabled={constellationsEnabled}
          constellationData={constellationData}
          colorByConstellation={colorByConstellation}
          showConstellationHulls={showConstellationHulls}
          showConstellationMst={showConstellationMst}
          showConstellationLabels={showConstellationLabels}
          constellationLabelsHoverOnly={constellationLabelsHoverOnly}
          hoveredConstellationId={hoveredConstellationId}
          onHoverConstellation={setHoveredConstellationId}
          activeConstellationId={activeConstellationId}
          onToggleConstellationPanel={handleToggleConstellationPanel}
          isConstellationPanelOpen={isConstellationPanelOpen}
          flyTargetConstellation={flyTargetConstellation}
          constellationPanelNode={
            <ConstellationControlPanel
              isOpen={isConstellationPanelOpen}
              onClose={() => setIsConstellationPanelOpen(false)}
              constellationsEnabled={constellationsEnabled}
              onToggleEnabled={(enabled) => {
                setConstellationsEnabled(enabled);
                if (enabled) {
                  setColorLens("constellations");
                }
              }}
              loading={loadingConstellations}
              minClusterSize={minClusterSize}
              onChangeMinClusterSize={setMinClusterSize}
              assignNoise={assignNoise}
              onChangeAssignNoise={setAssignNoise}
              colorByConstellation={colorByConstellation}
              onToggleColorByConstellation={() =>
                handleSelectColorLens(
                  colorByConstellation ? "fourth_dimension" : "constellations"
                )
              }
              showHulls={showConstellationHulls}
              onToggleShowHulls={() => setShowConstellationHulls((prev) => !prev)}
              showMst={showConstellationMst}
              onToggleShowMst={() => setShowConstellationMst((prev) => !prev)}
              showLabels={showConstellationLabels}
              onToggleShowLabels={() => setShowConstellationLabels((prev) => !prev)}
              labelsHoverOnly={constellationLabelsHoverOnly}
              onToggleLabelsHoverOnly={setConstellationLabelsHoverOnly}
              onHoverCluster={setHoveredConstellationId}
              data={constellationData}
              activeClusterId={activeConstellationId}
              onSelectCluster={handleSelectConstellation}
              onFlyToCluster={(cluster) => setFlyTargetConstellation({ ...cluster })}
              onRefresh={() => loadConstellations(true)}
              nodes={projectionData?.nodes || []}
              selectedTrackId={selectedNode?.id ?? null}
              onSelectTrack={handleSelectTrack}
              onLocateTrack={handleLocateTrack}
            />
          }
        />

        <TrackInspectorPanel
          selectedSummary={selectedNode}
          trackDetail={trackDetail}
          loadingDetail={loadingDetail}
          similarityData={similarityData}
          loadingSimilarity={loadingSimilarity}
          isDemo={projectionData?.is_demo_data ?? false}
          allNodes={projectionData?.nodes || []}
          onSelectTrack={handleSelectTrack}
          onClose={() => {
            setSelectedNode(null);
            setTrackDetail(null);
            setSimilarityData(null);
            setSphereActive(false);
          }}
          onLocateTrack={handleLocateTrack}
          onTrackRated={handleTrackRated}
          onAskChatbotAboutTrack={onAskChatbotAboutTrack}
        />
      </div>

      {/* Modal Guía Unificada y Glosario de Ejes Manuales */}
      <AlgorithmExplainerModal
        isOpen={isGuideOpen}
        onClose={() => setIsGuideOpen(false)}
        initialTab={guideInitialTab}
        highlightMetric={guideHighlightMetric}
        onApplyPreset={handleApplyPreset}
        activePresetId={activePresetId}
      />
    </div>
  );
};
