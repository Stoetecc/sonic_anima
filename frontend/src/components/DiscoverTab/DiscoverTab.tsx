import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Bookmark,
  BookmarkPlus,
  Calendar,
  Check,
  Clock,
  Compass,
  Disc3,
  Download,
  ExternalLink,
  EyeOff,
  FolderSync,
  HelpCircle,
  ListMusic,
  Loader2,
  Music,
  Pause,
  Play,
  RefreshCw,
  Search,
  SkipBack,
  SkipForward,
  Sparkles,
  Square,
  Star,
  Trash2,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { apiClient } from "../../api/client";
import { formatHms } from "../../utils/time";
import { getUiPreferences, updateUiPreference } from "../../utils/uiPreferences";
import {
  DiscoverAdvisorBriefingResponse,
  DiscoverAdvisorExplainResponse,
  RecommendationCardItem,
  RecommendationCategory,
  RecommendationEntityDetailResponse,
  RecommendationGraphSyncStatusResponse,
  RecommendationListResponse,
  RecommendationScope,
  RecommendationSeedWindow,
  RecommendationWishlistItem,
  SettingsSectionId,
} from "../../types";
import { usePlayerState, PlayerQueueItem } from "../../context/PlayerContext";
import { PlexStarRating } from "../common/PlexStarRating";
import { TrackArtwork } from "../common/TrackArtwork";
import { BackdropArt, hexToRgba } from "../LyricsTab/macroThemeVisuals";
import { DiscoverAdvisorPanel } from "./DiscoverAdvisorPanel";
import { DiscoverEntityDrawer, PlayableQueueTrack } from "./DiscoverEntityDrawer";
import { NewReleasesSection } from "./NewReleasesSection";
import "./DiscoverTab.css";

interface DiscoverTabProps {
  onNavigateToProcessing: () => void;
  onNavigateToSettings?: (section?: SettingsSectionId) => void;
}

type ActiveMainView = "local" | "external" | "new_releases" | "wishlist";

function getCategoryAccent(mainView: ActiveMainView, category: RecommendationCategory): string {
  if (mainView === "wishlist") return "#eab308";
  if (mainView === "new_releases") return "#f43f5e";
  switch (category) {
    case "artists":
      return "#f59e0b";
    case "albums":
      return "#10b981";
    case "tracks":
      return "#38bdf8";
    case "forgotten":
      return "#a855f7";
    default:
      return "#818cf8";
  }
}

function getEntityAccent(item: RecommendationCardItem): string {
  if (item.badge_kind === "forgotten_gem") return "#a855f7";
  if (item.entity_type === "album") return "#10b981";
  if (item.entity_type === "artist") return "#f59e0b";
  return "#38bdf8";
}

function getCardCssVars(accentColor: string): React.CSSProperties {
  return {
    "--card-accent": accentColor,
    "--card-border": hexToRgba(accentColor, 0.28),
    "--card-border-hover": hexToRgba(accentColor, 0.6),
    "--card-art-border": hexToRgba(accentColor, 0.58),
    "--card-glow-med": hexToRgba(accentColor, 0.22),
    "--card-pill-bg": hexToRgba(accentColor, 0.12),
    "--card-pill-border": hexToRgba(accentColor, 0.36),
  } as React.CSSProperties;
}

function formatClock(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return "0:00";
  const total = Math.floor(sec);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${s < 10 ? "0" : ""}${s}`;
}

export const DiscoverTab: React.FC<DiscoverTabProps> = ({
  onNavigateToProcessing,
}) => {
  const [mainView, setMainView] = useState<ActiveMainView>(
    () => getUiPreferences().discoverDefaultView
  );
  const [category, setCategory] = useState<RecommendationCategory>("all");
  const [seedWindow, setSeedWindow] = useState<RecommendationSeedWindow>(
    () => getUiPreferences().discoverDefaultSeedWindow
  );
  const [socialWeight, setSocialWeight] = useState<number>(
    () => getUiPreferences().discoverDefaultSocialWeight
  );
  const [maxPlays, setMaxPlays] = useState<number>(0);
  const [requireUnheardPlex, setRequireUnheardPlex] = useState<boolean>(false);
  const [searchText, setSearchText] = useState<string>("");
  const [debouncedSearch, setDebouncedSearch] = useState<string>("");

  const [recData, setRecData] = useState<RecommendationListResponse | null>(null);
  const [loadingRecs, setLoadingRecs] = useState<boolean>(false);
  const [recError, setRecError] = useState<string | null>(null);

  const [graphStatus, setGraphStatus] = useState<RecommendationGraphSyncStatusResponse | null>(
    null
  );
  const [showSyncOptions, setShowSyncOptions] = useState<boolean>(false);
  const [forceGraphRefresh, setForceGraphRefresh] = useState<boolean>(false);
  const [includeStation, setIncludeStation] = useState<boolean>(true);

  const [wishlistItems, setWishlistItems] = useState<RecommendationWishlistItem[]>([]);
  const [wishlistCounts, setWishlistCounts] = useState<{
    pending: number;
    acquired: number;
    newlyReconciled: number;
  }>({ pending: 0, acquired: 0, newlyReconciled: 0 });
  const [loadingWishlist, setLoadingWishlist] = useState<boolean>(false);

  // Caché en vivo de portadas y previews resueltas bajo demanda en modo externo
  const [resolvedMediaMap, setResolvedMediaMap] = useState<
    Record<string, { coverUrl: string; previewUrl: string }>
  >({});
  const [newReleasesQueue, setNewReleasesQueue] = useState<PlayableQueueTrack[]>([]);
  const [newReleasesCounts, setNewReleasesCounts] = useState<{
    outNow: number;
    comingSoon: number;
  }>({ outNow: 0, comingSoon: 0 });

  // Drawer de detalle de álbum / artista
  const [drawerCard, setDrawerCard] = useState<RecommendationCardItem | null>(null);
  const [drawerDetail, setDrawerDetail] = useState<RecommendationEntityDetailResponse | null>(null);
  const [drawerLoading, setDrawerLoading] = useState<boolean>(false);

  // Reproductor global unificado (PlayerContext)
  const {
    activeItem: globalActiveItem,
    isPlaying,
    playItem: playGlobalItem,
    playQueue: playGlobalQueue,
  } = usePlayerState();
  const activeTrack = globalActiveItem;

  // Debounce del buscador
  useEffect(() => {
    const t = setTimeout(() => setDebouncedSearch(searchText.trim()), 240);
    return () => clearTimeout(t);
  }, [searchText]);

  const wishlistedKeys = useMemo(() => {
    const s = new Set<string>();
    for (const w of wishlistItems) {
      if (w.status === "wishlist" || w.status === "acquired") {
        s.add(w.entity_key);
      }
    }
    if (recData?.items) {
      for (const it of recData.items) {
        if (it.wishlist_status === "wishlist" || it.wishlist_status === "acquired") {
          s.add(it.entity_key);
        }
      }
    }
    return s;
  }, [wishlistItems, recData]);

  // Estado del Asesor Explicativo Bajo Demanda (LM Studio)
  const [briefing, setBriefing] = useState<DiscoverAdvisorBriefingResponse | null>(null);
  const [briefingLoading, setBriefingLoading] = useState<boolean>(false);
  const [briefingError, setBriefingError] = useState<string | null>(null);
  const [advisorExplainMap, setAdvisorExplainMap] = useState<
    Record<string, DiscoverAdvisorExplainResponse>
  >({});
  const [advisorLoadingMap, setAdvisorLoadingMap] = useState<Record<string, boolean>>({});
  const [advisorErrorMap, setAdvisorErrorMap] = useState<Record<string, string>>({});

  const itemsByKey = useMemo(() => {
    const m = new Map<string, RecommendationCardItem>();
    for (const it of recData?.items || []) {
      m.set(it.entity_key, it);
    }
    return m;
  }, [recData?.items]);

  const handleRequestExplain = useCallback(
    async (item: RecommendationCardItem, forceRefresh: boolean = false) => {
      const ek = item.entity_key;
      setAdvisorLoadingMap((prev) => ({ ...prev, [ek]: true }));
      setAdvisorErrorMap((prev) => {
        const next = { ...prev };
        delete next[ek];
        return next;
      });
      try {
        const res = await apiClient.explainDiscoverRecommendation({
          entity_key: item.entity_key,
          scope: item.scope,
          entity_type: item.entity_type,
          badge_kind: item.badge_kind,
          artist: item.artist,
          title: item.title,
          album: item.album,
          genre: item.genre,
          year: item.year ?? null,
          score: item.score,
          social_score: item.social_score,
          acoustic_score: item.acoustic_score,
          reason_primary: item.reason_primary,
          reason_secondary: item.reason_secondary,
          similar_to: item.similar_to,
          representative_track_id: item.representative_track_id ?? null,
          track_ids: item.track_ids,
          user_play_count: item.user_play_count,
          plex_view_count: item.plex_view_count,
          user_rating: item.user_rating,
          last_played_at: item.last_played_at ?? null,
          seed_window: seedWindow,
          force_refresh: forceRefresh,
        });
        setAdvisorExplainMap((prev) => ({ ...prev, [ek]: res }));
      } catch (err) {
        setAdvisorErrorMap((prev) => ({
          ...prev,
          [ek]: err instanceof Error ? err.message : "Error consultando a LM Studio",
        }));
      } finally {
        setAdvisorLoadingMap((prev) => ({ ...prev, [ek]: false }));
      }
    },
    [seedWindow]
  );

  const handleGenerateBriefing = useCallback(
    async (forceRefresh: boolean = false) => {
      const items = recData?.items || [];
      if (items.length === 0) return;
      setBriefingLoading(true);
      setBriefingError(null);
      try {
        const effScope: RecommendationScope = mainView === "external" ? "external" : "local";
        const effCat = effScope === "external" && category === "forgotten" ? "all" : category;
        const res = await apiClient.generateDiscoverBriefing({
          scope: effScope,
          category: effCat,
          seed_window: seedWindow,
          force_refresh: forceRefresh,
          items: items.slice(0, 15).map((it) => ({
            entity_key: it.entity_key,
            entity_type: it.entity_type,
            badge_kind: it.badge_kind,
            artist: it.artist,
            title: it.title,
            album: it.album,
            genre: it.genre,
            score: it.score,
            reason_primary: it.reason_primary,
            similar_to: it.similar_to,
            unheard_tracks: it.unheard_tracks,
            user_play_count: it.user_play_count,
            user_rating: it.user_rating,
          })),
        });
        setBriefing(res);
      } catch (err) {
        setBriefingError(
          err instanceof Error ? err.message : "No se pudo generar el briefing con LM Studio"
        );
      } finally {
        setBriefingLoading(false);
      }
    },
    [recData?.items, mainView, category, seedWindow]
  );

  // Cargar recomendaciones
  const recsAbortRef = useRef<AbortController | null>(null);

  const loadRecommendations = useCallback(
    async (targetScope?: RecommendationScope) => {
      recsAbortRef.current?.abort();
      const controller = new AbortController();
      recsAbortRef.current = controller;

      const effectiveScope: RecommendationScope =
        targetScope || (mainView === "external" ? "external" : "local");
      setLoadingRecs(true);
      setRecError(null);
      try {
        const effectiveCat =
          effectiveScope === "external" && category === "forgotten" ? "all" : category;
        const res = await apiClient.fetchRecommendations(
          {
            scope: effectiveScope,
            category: effectiveCat,
            seed_window: seedWindow,
            social_weight: socialWeight,
            max_plays: maxPlays,
            require_unheard_plex: requireUnheardPlex,
            search: debouncedSearch,
            limit: 84,
          },
          { signal: controller.signal }
        );
        if (controller.signal.aborted) return;
        setRecData(res);
      } catch (err) {
        if (controller.signal.aborted || (err instanceof Error && err.name === "AbortError")) return;
        setRecError(err instanceof Error ? err.message : "Error cargando recomendaciones");
      } finally {
        if (!controller.signal.aborted) setLoadingRecs(false);
      }
    },
    [
      mainView,
      category,
      seedWindow,
      socialWeight,
      maxPlays,
      requireUnheardPlex,
      debouncedSearch,
    ]
  );

  const loadWishlist = useCallback(async () => {
    setLoadingWishlist(true);
    try {
      const res = await apiClient.fetchRecommendationsWishlist(true, false);
      setWishlistItems(res.items);
      setWishlistCounts({
        pending: res.wishlist_count,
        acquired: res.acquired_count,
        newlyReconciled: res.newly_reconciled,
      });
    } catch {
      // ignore
    } finally {
      setLoadingWishlist(false);
    }
  }, []);

  useEffect(() => {
    if (mainView === "wishlist") {
      loadWishlist();
    } else if (mainView === "local" || mainView === "external") {
      loadRecommendations(mainView);
    }
  }, [mainView, loadRecommendations, loadWishlist]);

  // Estado y polling de sincronización del grafo Last.fm
  const wasSyncRunningRef = useRef<boolean>(false);
  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const poll = async () => {
      try {
        const st = await apiClient.fetchRecommendationsGraphStatus();
        if (cancelled) return;
        setGraphStatus(st);
        const active = st.is_running || st.is_paused;
        if (wasSyncRunningRef.current && !active && st.state === "COMPLETED") {
          loadRecommendations();
        }
        wasSyncRunningRef.current = active;
        timer = setTimeout(poll, active ? 1200 : 8000);
      } catch {
        if (!cancelled) {
          timer = setTimeout(poll, 8000);
        }
      }
    };

    poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [loadRecommendations]);

  // Prefetch progresivo y suave de portadas externas para las primeras tarjetas visibles
  useEffect(() => {
    if (mainView !== "external" || !recData?.items?.length) return;
    let aborted = false;

    const unresolved = recData.items
      .filter(
        (it) =>
          !it.cover_url &&
          !resolvedMediaMap[it.entity_key]?.coverUrl
      )
      .slice(0, 16);

    if (unresolved.length === 0) return;

    (async () => {
      for (const item of unresolved) {
        if (aborted) break;
        try {
          const res = await apiClient.resolveExternalPreview({
            entity_type: item.entity_type,
            artist: item.artist,
            title: item.title,
            album: item.album,
          });
          if (aborted) break;
          if (res.cover_url || res.preview_url) {
            setResolvedMediaMap((prev) => ({
              ...prev,
              [item.entity_key]: {
                coverUrl: res.cover_url,
                previewUrl: res.preview_url,
              },
            }));
          }
        } catch {
          // continuar silenciosamente
        }
      }
    })();

    return () => {
      aborted = true;
    };
  }, [mainView, recData?.items]); // eslint-disable-line react-hooks/exhaustive-deps

  const playableToGlobalItem = useCallback((t: PlayableQueueTrack): PlayerQueueItem => {
    const isLocal = t.scope === "local" && Boolean(t.localTrackId);
    return {
      queueKey: t.queueKey,
      scope: isLocal ? "local" : "external",
      trackId: isLocal ? t.localTrackId ?? undefined : undefined,
      artworkTrackId: t.artworkTrackId,
      title: t.title,
      artist: t.artist,
      album: t.album,
      durationSec: t.durationSec || (isLocal ? 0 : 30),
      previewUrl: t.previewUrl,
      coverUrl: t.coverUrl,
      externalEntityType: t.title ? "track" : t.album ? "album" : "artist",
      userRating: t.userRating,
      externalLinks: t.externalLinks,
    };
  }, []);

  const cardToQueueTrack = useCallback(
    (item: RecommendationCardItem): PlayableQueueTrack => {
      const media = resolvedMediaMap[item.entity_key];
      const isLocal = item.scope === "local" && Boolean(item.representative_track_id);
      return {
        queueKey: `${item.scope}::${item.entity_key}`,
        scope: isLocal ? "local" : "external",
        artist: item.artist,
        title: item.title || item.album || item.artist,
        album: item.album,
        durationSec: item.duration_sec || (isLocal ? 0 : 30),
        localTrackId: item.representative_track_id,
        artworkTrackId: item.artwork_track_id,
        coverUrl: media?.coverUrl || item.cover_url,
        previewUrl: media?.previewUrl || item.preview_url,
        userRating: item.user_rating,
        externalLinks: item.external_links,
      };
    },
    [resolvedMediaMap]
  );

  const handlePlayQueueItem = (
    target: PlayableQueueTrack,
    customQueue?: PlayableQueueTrack[]
  ) => {
    const nextQueue =
      customQueue && customQueue.length > 0
        ? customQueue
        : recData?.items?.length
        ? recData.items.map(cardToQueueTrack)
        : [target];

    const globalQueue = nextQueue.map(playableToGlobalItem);
    const globalTarget = playableToGlobalItem(target);
    const foundIdx = globalQueue.findIndex((q) => q.queueKey === globalTarget.queueKey);
    if (foundIdx >= 0) {
      playGlobalQueue(globalQueue, foundIdx);
    } else {
      playGlobalItem(globalTarget, globalQueue);
    }
  };

  const handleOpenDrawer = async (card: RecommendationCardItem) => {
    setDrawerCard(card);
    setDrawerDetail(null);
    setDrawerLoading(true);
    try {
      const det = await apiClient.fetchRecommendationEntityDetail({
        scope: card.scope,
        entity_type: card.entity_type,
        artist: card.artist,
        title: card.title,
        album: card.album,
        track_id: card.representative_track_id ?? undefined,
      });
      setDrawerDetail(det);
      if (det.cover_url || det.preview_url) {
        setResolvedMediaMap((prev) => ({
          ...prev,
          [card.entity_key]: {
            coverUrl: det.cover_url || prev[card.entity_key]?.coverUrl || "",
            previewUrl: det.preview_url || prev[card.entity_key]?.previewUrl || "",
          },
        }));
      }
    } catch {
      setDrawerDetail(null);
    } finally {
      setDrawerLoading(false);
    }
  };

  const handleFeedback = async (
    card: RecommendationCardItem,
    status: "wishlist" | "dismissed" | "snoozed" | "clear"
  ) => {
    const media = resolvedMediaMap[card.entity_key];
    try {
      await apiClient.saveRecommendationFeedback({
        entity_type: card.entity_type,
        status,
        artist: card.artist,
        title: card.title,
        album: card.album,
        entity_key: card.entity_key,
        cover_url: media?.coverUrl || card.cover_url,
        local_track_id: card.representative_track_id,
        reason_summary: card.reason_primary,
      });

      if (status === "dismissed" || status === "snoozed") {
        setRecData((prev) =>
          prev
            ? {
                ...prev,
                items: prev.items.filter((it) => it.entity_key !== card.entity_key),
              }
            : prev
        );
      } else {
        const nextWish = status === "clear" ? null : status;
        setRecData((prev) =>
          prev
            ? {
                ...prev,
                items: prev.items.map((it) =>
                  it.entity_key === card.entity_key
                    ? { ...it, wishlist_status: nextWish }
                    : it
                ),
              }
            : prev
        );
        loadWishlist();
      }
    } catch {
      // ignore
    }
  };

  const handleDrawerAddWishlist = async (
    entityType: "track" | "album" | "artist",
    artist: string,
    title: string,
    album: string,
    coverUrl: string
  ) => {
    await apiClient.saveRecommendationFeedback({
      entity_type: entityType,
      status: "wishlist",
      artist,
      title,
      album,
      cover_url: coverUrl,
    });
    loadWishlist();
  };

  const handleStartGraphSync = async () => {
    try {
      const st = await apiClient.startRecommendationsGraphSync({
        seed_window: seedWindow,
        max_seed_artists: 65,
        max_seed_tracks: 45,
        include_station: includeStation,
        force_refresh: forceGraphRefresh,
      });
      setGraphStatus(st);
    } catch (err) {
      setRecError(err instanceof Error ? err.message : "No se pudo iniciar la sincronización");
    }
  };

  const allVisibleLocalTrackIds = useMemo(() => {
    if (!recData?.items) return [];
    const seen = new Set<number>();
    const out: number[] = [];
    for (const item of recData.items) {
      for (const tid of item.track_ids || []) {
        if (tid > 0 && !seen.has(tid)) {
          seen.add(tid);
          out.push(tid);
        }
      }
    }
    return out;
  }, [recData?.items]);

  const handleExportM3u = async () => {
    if (allVisibleLocalTrackIds.length === 0) return;
    try {
      const blob = await apiClient.exportRecommendationsM3u(
        allVisibleLocalTrackIds,
        `sonic_anima_${category}_${seedWindow}`
      );
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `recomendaciones_${category}_${seedWindow}.m3u8`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setRecError(err instanceof Error ? err.message : "Error exportando lista M3U8");
    }
  };

  const handleExportWishlistJson = () => {
    const blob = new Blob([JSON.stringify(wishlistItems, null, 2)], {
      type: "application/json;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "sonic_anima_wishlist.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const kpis = recData?.library_kpis || {};
  const counts = recData?.counts_by_category || {};
  const graphSummary = graphStatus?.graph_summary;
  const isSyncActive = Boolean(graphStatus?.is_running || graphStatus?.is_paused);

  const activeAccentHex = getCategoryAccent(mainView, category);
  const dtsThemeStyle = useMemo(
    () =>
      ({
        "--dts-accent": activeAccentHex,
        "--dts-border": hexToRgba(activeAccentHex, 0.3),
        "--dts-border-strong": hexToRgba(activeAccentHex, 0.54),
        "--dts-glow-soft": hexToRgba(activeAccentHex, 0.11),
        "--dts-glow-med": hexToRgba(activeAccentHex, 0.2),
      }) as React.CSSProperties,
    [activeAccentHex]
  );

  const heroArtworkTrackId = useMemo(() => {
    if (activeTrack?.artworkTrackId) return activeTrack.artworkTrackId;
    const foundLocal = recData?.items?.find((it) => it.artwork_track_id && it.artwork_track_id > 0);
    return foundLocal?.artwork_track_id ?? null;
  }, [activeTrack?.artworkTrackId, recData?.items]);

  const heroExtCoverUrl = useMemo(() => {
    if (heroArtworkTrackId) return "";
    if (activeTrack?.coverUrl) return activeTrack.coverUrl;
    for (const it of recData?.items || []) {
      const c = resolvedMediaMap[it.entity_key]?.coverUrl || it.cover_url;
      if (c) return c;
    }
    return "";
  }, [heroArtworkTrackId, activeTrack?.coverUrl, recData?.items, resolvedMediaMap]);

  const totalLibTracks = Math.max(1, kpis.total_tracks ?? 0);
  const unheardTracksPct = Math.min(
    100,
    Math.round(((kpis.unheard_tracks ?? 0) / totalLibTracks) * 100)
  );
  const graphLinksCount = graphSummary?.similar_artist_links ?? kpis.similar_artist_links ?? 0;

  const activeViewLabel =
    mainView === "wishlist"
      ? "Wishlist de Adquisición"
      : mainView === "new_releases"
      ? "New Releases (Out Now & Coming Soon)"
      : mainView === "external"
      ? "Fuera de mi librería"
      : category === "forgotten"
      ? "Joyas olvidadas"
      : category === "albums"
      ? "Álbumes pendientes"
      : category === "artists"
      ? "Artistas sin estrenar"
      : category === "tracks"
      ? "Pistas recomendadas"
      : "Radar Híbrido";

  return (
    <div
      className={`discover-tab-root dts-soul-theme${
        category !== "all" || mainView !== "local" ? " has-active-accent" : ""
      }`}
      style={dtsThemeStyle}
    >
      <div className="discover-scroll-area">
        {/* Cabecera Atmosférica "Alma Musical" */}
        <header className="discover-hero-bar">
          <div className="dts-bg-layer">
            {heroArtworkTrackId ? (
              <BackdropArt trackId={heroArtworkTrackId} className="dts-bg-art" />
            ) : heroExtCoverUrl ? (
              <img src={heroExtCoverUrl} alt="" aria-hidden="true" className="dts-bg-art" />
            ) : null}
            <div className="dts-bg-scrim dts-hero-scrim" />
          </div>
          <div className="dts-accent-bar" />

          <div className="dts-hero-title-wrap">
            <div className="dts-hero-icon" aria-hidden="true">
              <Compass size={19} />
            </div>
            <div className="dts-hero-title-text">
              <div className="discover-hero-title-row">
                <h2 className="discover-hero-title">
                  Descubrimiento & Recomendaciones Híbridas (Last.fm + MERT/CLAP)
                </h2>
                <span className="dts-active-pill">
                  <span
                    className="dts-dot-sm"
                    style={{
                      backgroundColor: activeAccentHex,
                      boxShadow: `0 0 8px ${activeAccentHex}`,
                    }}
                  />
                  <span>{activeViewLabel}</span>
                </span>
                {recData && (
                  <span className="discover-kpi-pill">
                    Motor: <strong>{recData.latency_ms} ms</strong>
                  </span>
                )}
              </div>
              <p className="discover-hero-subtitle">
                Contrasta el grafo colaborativo de Last.fm con tu similitud acústica MERT/CLAP y Plex 5★ para descubrir joyas sin escuchar en tu librería o explorar lanzamientos externos con previews de 30s.
              </p>
            </div>
          </div>

          <div className="discover-hero-actions">
            {mainView === "new_releases" && newReleasesQueue.length > 0 && (
              <button
                type="button"
                className="disc-btn disc-btn-rose"
                onClick={() => handlePlayQueueItem(newReleasesQueue[0], newReleasesQueue)}
              >
                <Play size={14} />
                <span>Escuchar cola de lanzamientos ({newReleasesQueue.length})</span>
              </button>
            )}

            {(mainView === "local" || mainView === "external") &&
              recData &&
              recData.items.length > 0 && (
                <>
                  <button
                    type="button"
                    className="disc-btn disc-btn-purple"
                    disabled={briefingLoading}
                    onClick={() => handleGenerateBriefing(false)}
                    title="Generar bajo demanda un Briefing editorial con LM Studio sobre tu selección actual"
                  >
                    {briefingLoading ? (
                      <Loader2 size={14} className="animate-spin" />
                    ) : (
                      <Sparkles size={14} />
                    )}
                    <span>{briefingLoading ? "Generando Briefing..." : "Briefing IA"}</span>
                  </button>
                  <button
                    type="button"
                    className="disc-btn disc-btn-primary"
                    onClick={() => {
                      const fullQ = recData.items.map(cardToQueueTrack);
                      if (fullQ.length > 0) handlePlayQueueItem(fullQ[0], fullQ);
                    }}
                  >
                    <Play size={14} />
                    <span>
                      {mainView === "local" ? "Reproducir selección" : "Escuchar cola de previews"}
                    </span>
                  </button>
                </>
              )}

            {mainView === "local" && allVisibleLocalTrackIds.length > 0 && (
              <button
                type="button"
                className="disc-btn"
                onClick={handleExportM3u}
                title="Exportar recomendaciones locales actuales a archivo .m3u8"
              >
                <Download size={14} />
                <span>Exportar .M3U8</span>
              </button>
            )}

            <button
              type="button"
              className="disc-btn"
              onClick={() => setShowSyncOptions((v) => !v)}
            >
              <span
                className="dts-dot-sm"
                style={{
                  backgroundColor: isSyncActive
                    ? "#c084fc"
                    : recData?.graph_synced
                    ? "#34d399"
                    : "#64748b",
                  boxShadow: recData?.graph_synced ? "0 0 6px #34d399" : "none",
                }}
              />
              <RefreshCw size={14} className={isSyncActive ? "animate-spin" : ""} />
              <span>
                {isSyncActive
                  ? `Sincronizando (${graphStatus?.progress_pct ?? 0}%)`
                  : "Grafo Last.fm"}
              </span>
            </button>
          </div>
        </header>

        {/* 4 Tarjetas KPI (mismo formato visual que LyricsTab) */}
        <section className="discover-kpi-grid">
          <div className="discover-kpi-card accent-cyan">
            <span className="dts-kpi-label">
              <span className="dts-dot-sm" style={{ backgroundColor: "#38bdf8" }} />
              Sin Escuchar en Librería
            </span>
            <strong className="dts-kpi-val">
              {(kpis.unheard_tracks ?? 0).toLocaleString("es-ES")}
            </strong>
            <span className="dts-kpi-sub">
              {unheardTracksPct}% de {(kpis.total_tracks ?? 0).toLocaleString("es-ES")} pistas completadas
            </span>
            <div className="dts-kpi-bar">
              <div
                className="dts-kpi-bar-fill"
                style={{ width: `${unheardTracksPct}%`, backgroundColor: "#38bdf8" }}
              />
            </div>
          </div>

          <div className="discover-kpi-card accent-emerald">
            <span className="dts-kpi-label">
              <span className="dts-dot-sm" style={{ backgroundColor: "#10b981" }} />
              Álbumes al 0%
            </span>
            <strong className="dts-kpi-val">
              {(kpis.unheard_albums ?? 0).toLocaleString("es-ES")}
            </strong>
            <span className="dts-kpi-sub">
              Discos pendientes de estrenar en disco
            </span>
            <div className="dts-kpi-bar">
              <div
                className="dts-kpi-bar-fill"
                style={{
                  width: `${Math.min(100, Math.round(((kpis.unheard_albums ?? 0) / 1500) * 100))}%`,
                  backgroundColor: "#10b981",
                }}
              />
            </div>
          </div>

          <div className="discover-kpi-card accent-amber">
            <span className="dts-kpi-label">
              <span className="dts-dot-sm" style={{ backgroundColor: "#f59e0b" }} />
              Artistas Vírgenes
            </span>
            <strong className="dts-kpi-val">
              {(kpis.unheard_artists ?? 0).toLocaleString("es-ES")}
            </strong>
            <span className="dts-kpi-sub">
              {wishlistCounts.pending || kpis.wishlist_pending || 0} en Wishlist ·{" "}
              {wishlistCounts.acquired || kpis.wishlist_acquired || 0} adquiridos
            </span>
            <div className="dts-kpi-bar">
              <div
                className="dts-kpi-bar-fill"
                style={{
                  width: `${Math.min(100, Math.round(((kpis.unheard_artists ?? 0) / 600) * 100))}%`,
                  backgroundColor: "#f59e0b",
                }}
              />
            </div>
          </div>

          <div className="discover-kpi-card accent-purple">
            <span className="dts-kpi-label">
              <span className="dts-dot-sm" style={{ backgroundColor: "#a855f7" }} />
              Grafo Last.fm Cacheado
            </span>
            <strong className="dts-kpi-val">
              {graphLinksCount.toLocaleString("es-ES")}
            </strong>
            <span className="dts-kpi-sub">
              {graphSummary?.seed_artists_cached ?? 0} semillas ·{" "}
              {graphSummary?.top_releases_cached ?? 0} álbumes top
            </span>
            <div className="dts-kpi-bar">
              <div
                className="dts-kpi-bar-fill"
                style={{
                  width: graphLinksCount > 0 ? "100%" : "8%",
                  backgroundColor: "#a855f7",
                }}
              />
            </div>
          </div>
        </section>

        {/* Banner de Sincronización del Grafo Colaborativo Last.fm */}
        {(showSyncOptions || isSyncActive || (recData && !recData.graph_synced)) && (
          <section className="discover-sync-banner">
            <div className="discover-sync-row">
              <div className="discover-sync-info">
                <span className={`dts-phase-chip ${isSyncActive ? "is-running" : ""}`}>
                  {isSyncActive ? "SINCRONIZANDO" : recData?.graph_synced ? "CACHEADO" : "PENDIENTE"}
                </span>
                <Sparkles size={15} className="text-purple-400" />
                <span>
                  {isSyncActive ? (
                    <>
                      <strong>{graphStatus?.current_item || "Consultando API de Last.fm..."}</strong>{" "}
                      ({graphStatus?.processed}/{graphStatus?.total})
                      {graphStatus?.eta_seconds != null &&
                        ` · ETA ~${formatHms(Math.ceil(graphStatus.eta_seconds))}`}
                    </>
                  ) : !recData?.graph_synced ? (
                    <>
                      <strong>Grafo de Last.fm aún no sincronizado:</strong> estás viendo
                      recomendaciones por historial local + similitud acústica MERT/CLAP. Pulsa{" "}
                      <em>Iniciar sincronización</em> (~1 min) para activar el cruce colaborativo de
                      Last.fm y el modo <em>Fuera de mi librería</em>.
                    </>
                  ) : (
                    <>
                      Caché Last.fm lista:{" "}
                      <strong>{graphSummary?.seed_artists_cached ?? 0}</strong> artistas de referencia ·{" "}
                      <strong>{graphSummary?.top_releases_cached ?? 0}</strong> álbumes top ·{" "}
                      <strong>{graphSummary?.similar_track_links ?? 0}</strong> pistas similares.
                    </>
                  )}
                </span>
              </div>

              <div style={{ display: "flex", alignItems: "center", gap: "0.55rem", flexWrap: "wrap" }}>
                {!isSyncActive ? (
                  <>
                    <label className="dts-chk-pill">
                      <input
                        type="checkbox"
                        checked={includeStation}
                        onChange={(e) => setIncludeStation(e.target.checked)}
                      />
                      <span>Incluir radio recomendada</span>
                    </label>
                    <label className="dts-chk-pill">
                      <input
                        type="checkbox"
                        checked={forceGraphRefresh}
                        onChange={(e) => setForceGraphRefresh(e.target.checked)}
                      />
                      <span>Forzar refresco completo</span>
                    </label>
                    <button
                      type="button"
                      className="disc-btn disc-btn-purple disc-btn-sm"
                      onClick={handleStartGraphSync}
                    >
                      <RefreshCw size={13} />
                      <span>Iniciar sincronización</span>
                    </button>
                  </>
                ) : (
                  <>
                    {graphStatus?.is_running ? (
                      <button
                        type="button"
                        className="disc-btn disc-btn-sm"
                        onClick={() => apiClient.pauseRecommendationsGraphSync().then(setGraphStatus)}
                      >
                        <Pause size={13} />
                        <span>Pausar</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="disc-btn disc-btn-primary disc-btn-sm"
                        onClick={() => apiClient.resumeRecommendationsGraphSync().then(setGraphStatus)}
                      >
                        <Play size={13} />
                        <span>Reanudar</span>
                      </button>
                    )}
                    <button
                      type="button"
                      className="disc-btn disc-btn-sm"
                      onClick={() => apiClient.stopRecommendationsGraphSync().then(setGraphStatus)}
                    >
                      <Square size={13} />
                      <span>Detener</span>
                    </button>
                  </>
                )}
              </div>
            </div>

            {isSyncActive && (
              <div className="discover-sync-progress-track">
                <div
                  className="discover-sync-progress-fill"
                  style={{ width: `${Math.min(100, graphStatus?.progress_pct ?? 0)}%` }}
                />
              </div>
            )}

            {graphStatus?.last_error && (
              <div style={{ fontSize: "0.75rem", color: "var(--danger)" }}>
                {graphStatus.last_error}
              </div>
            )}
          </section>
        )}

        {/* Barra de Navegación (Ámbito + Sub-pestañas tipo Last.fm Pro + Filtros) */}
        <section className="discover-controls-deck">
          <div className="discover-top-nav-row">
            <div className="discover-scope-segmented" role="tablist">
              <button
                type="button"
                className={`discover-scope-btn ${mainView === "local" ? "active" : ""}`}
                onClick={() => setMainView("local")}
              >
                <Disc3 size={14} />
                <span>En mi librería (Sin escuchar)</span>
              </button>
              <button
                type="button"
                className={`discover-scope-btn ${mainView === "external" ? "active" : ""}`}
                onClick={() => {
                  if (category === "forgotten") setCategory("all");
                  setMainView("external");
                }}
              >
                <Compass size={14} />
                <span>Fuera de mi librería (Descubrir)</span>
              </button>
              <button
                type="button"
                className={`discover-scope-btn ${mainView === "new_releases" ? "active" : ""}`}
                onClick={() => setMainView("new_releases")}
              >
                <Calendar size={14} />
                <span>
                  New Releases
                  {newReleasesCounts.outNow + newReleasesCounts.comingSoon > 0
                    ? ` (${newReleasesCounts.outNow + newReleasesCounts.comingSoon})`
                    : ""}
                </span>
              </button>
              <button
                type="button"
                className={`discover-scope-btn ${mainView === "wishlist" ? "active" : ""}`}
                onClick={() => setMainView("wishlist")}
              >
                <Bookmark size={14} />
                <span>
                  Wishlist ({wishlistCounts.pending || kpis.wishlist_pending || 0})
                </span>
              </button>
            </div>

            {(mainView === "local" || mainView === "external") && (
              <div className="discover-subtabs">
                {(
                  [
                    { id: "all", label: "Todo", color: "#818cf8" },
                    { id: "artists", label: "Artistas", color: "#f59e0b" },
                    { id: "albums", label: "Álbumes", color: "#10b981" },
                    { id: "tracks", label: "Pistas", color: "#38bdf8" },
                    ...(mainView === "local"
                      ? [{ id: "forgotten", label: "Joyas olvidadas", color: "#a855f7" }]
                      : []),
                  ] as Array<{ id: RecommendationCategory; label: string; color: string }>
                ).map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    className={`discover-subtab-btn ${category === t.id ? "active" : ""}`}
                    style={
                      {
                        "--cat-accent": t.color,
                        "--cat-glow": hexToRgba(t.color, 0.18),
                        "--cat-border": hexToRgba(t.color, 0.56),
                      } as React.CSSProperties
                    }
                    onClick={() => setCategory(t.id)}
                  >
                    <span className="dts-dot-sm" style={{ backgroundColor: t.color }} />
                    <span>{t.label}</span>
                    <span className="discover-subtab-count">{counts[t.id] ?? 0}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {(mainView === "local" || mainView === "external") && (
            <div className="discover-filters-row">
              <div className="discover-filter-group discover-tooltip-anchor">
                <label
                  htmlFor="discover-taste-base-select"
                  className="discover-filter-label-with-help"
                >
                  <span>Basado en:</span>
                  <HelpCircle size={13} className="discover-help-icon" aria-hidden="true" />
                </label>
                <select
                  id="discover-taste-base-select"
                  className="discover-select"
                  value={seedWindow}
                  onChange={(e) => setSeedWindow(e.target.value as RecommendationSeedWindow)}
                >
                  <option value="30d">Últimos 30 días</option>
                  <option value="90d">Últimos 3 meses</option>
                  <option value="180d">Últimos 6 meses</option>
                  <option value="365d">Último año</option>
                  <option value="all">Todo el historial Last.fm</option>
                  <option value="plex_favorites">Solo mis 4★–5★ de Plex</option>
                </select>
                <div className="discover-hover-tooltip" role="tooltip">
                  <div className="discover-hover-tooltip-title">
                    ¿En qué se basan las recomendaciones?
                  </div>
                  <p>
                    Elige qué artistas y canciones tuyas se usan como referencia para encontrar música
                    parecida (en el grafo de Last.fm y en la similitud acústica MERT + CLAP):
                  </p>
                  <ul>
                    <li>
                      <strong>30 días – 1 año:</strong> tus scrobbles recientes (+ empuje a tus 4★–5★
                      de Plex) para reflejar tu etapa actual.
                    </li>
                    <li>
                      <strong>Todo el historial:</strong> tu gusto global de siempre en Last.fm.
                    </li>
                    <li>
                      <strong>Solo mis 4★–5★ de Plex:</strong> ignora las reproducciones y usa solo
                      tus favoritos puntuados.
                    </li>
                  </ul>
                  <p className="discover-hover-tooltip-note">
                    También decide qué artistas se consultan al pulsar{" "}
                    <em>Sincronizar grafo Last.fm</em>.
                  </p>
                </div>
              </div>

              {mainView === "local" && (
                <>
                  <div className="discover-filter-group">
                    <span>Acústico</span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      value={Math.round(socialWeight * 100)}
                      onChange={(e) => setSocialWeight(Number(e.target.value) / 100)}
                      className="discover-balance-slider"
                      title="Balance entre afinidad acústica MERT+CLAP (izquierda) y grafo colaborativo Last.fm (derecha)"
                    />
                    <span>Last.fm ({Math.round(socialWeight * 100)}%)</span>
                  </div>

                  {category !== "forgotten" && (
                    <label className="discover-filter-group">
                      <span>Escuchas máx.:</span>
                      <select
                        className="discover-select"
                        value={maxPlays}
                        onChange={(e) => setMaxPlays(Number(e.target.value))}
                      >
                        <option value={0}>0 escuchas (estricto)</option>
                        <option value={2}>≤ 2 escuchas</option>
                        <option value={5}>≤ 5 escuchas</option>
                      </select>
                    </label>
                  )}

                  <label className="discover-filter-group" style={{ cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={requireUnheardPlex}
                      onChange={(e) => setRequireUnheardPlex(e.target.checked)}
                    />
                    <span>0 también en Plex</span>
                  </label>
                </>
              )}

              <div className="discover-search-wrap">
                <Search size={14} />
                <input
                  type="text"
                  className="discover-search-input"
                  placeholder="Filtrar artista, álbum, motivo..."
                  value={searchText}
                  onChange={(e) => setSearchText(e.target.value)}
                />
                {searchText && (
                  <button
                    type="button"
                    onClick={() => setSearchText("")}
                    style={{
                      position: "absolute",
                      right: "0.45rem",
                      background: "none",
                      border: "none",
                      color: "var(--text-muted)",
                      cursor: "pointer",
                    }}
                  >
                    <X size={13} />
                  </button>
                )}
              </div>
            </div>
          )}
        </section>

        {/* Mensaje de error si ocurre */}
        {recError && (
          <div
            style={{
              padding: "0.7rem 1rem",
              borderRadius: "10px",
              background: "rgba(239, 68, 68, 0.14)",
              border: "1px solid rgba(239, 68, 68, 0.4)",
              color: "#fecaca",
              fontSize: "0.8rem",
            }}
          >
            {recError}
          </div>
        )}

        {/* =================================================================
            VISTA NEW RELEASES (OUT NOW & COMING SOON ESTILO LAST.FM)
            ================================================================= */}
        {mainView === "new_releases" ? (
          <NewReleasesSection
            seedWindow={seedWindow}
            onSeedWindowChange={setSeedWindow}
            wishlistedKeys={wishlistedKeys}
            resolvedMediaMap={resolvedMediaMap}
            onResolvedMedia={(ekey, coverUrl, previewUrl) =>
              setResolvedMediaMap((prev) => ({
                ...prev,
                [ekey]: {
                  coverUrl: coverUrl || prev[ekey]?.coverUrl || "",
                  previewUrl: previewUrl || prev[ekey]?.previewUrl || "",
                },
              }))
            }
            activeQueueKey={activeTrack?.queueKey || null}
            isPlaying={isPlaying}
            onPlayQueueItem={handlePlayQueueItem}
            onOpenDrawer={handleOpenDrawer}
            onFeedback={handleFeedback}
            onExposePlayableQueue={setNewReleasesQueue}
            onCountsChange={(outNow, comingSoon) =>
              setNewReleasesCounts({ outNow, comingSoon })
            }
          />
        ) : mainView !== "wishlist" ? (
          <>
            <DiscoverAdvisorPanel
              briefing={briefing}
              loading={briefingLoading}
              error={briefingError}
              itemsByKey={itemsByKey}
              onRegenerate={() => handleGenerateBriefing(true)}
              onClose={() => {
                setBriefing(null);
                setBriefingError(null);
              }}
              onOpenCard={(it) => handleOpenDrawer(it)}
              onPlayCard={(it) => handlePlayQueueItem(cardToQueueTrack(it))}
            />
            {loadingRecs && !recData ? (
            <div className="discover-empty-state">
              <Loader2 size={28} className="animate-spin text-sky-400" />
              <span>Calculando recomendaciones híbridas sobre tu biblioteca...</span>
            </div>
          ) : !recData || recData.items.length === 0 ? (
            <div className="discover-empty-state">
              <Compass size={32} className="text-slate-500" />
              <strong>
                {mainView === "external" && !recData?.graph_synced
                  ? "Sincroniza primero el grafo de Last.fm para descubrir artistas y discos fuera de tu librería"
                  : "No hay recomendaciones que coincidan con los filtros actuales"}
              </strong>
              {mainView === "external" && !recData?.graph_synced && (
                <button
                  type="button"
                  className="disc-btn disc-btn-primary"
                  onClick={handleStartGraphSync}
                >
                  <RefreshCw size={14} />
                  <span>Sincronizar grafo Last.fm ahora</span>
                </button>
              )}
            </div>
          ) : (
            <div className="discover-cards-grid">
              {recData.items.map((item) => {
                const qTrack = cardToQueueTrack(item);
                const isCardActive = activeTrack?.queueKey === qTrack.queueKey;
                const extCover =
                  resolvedMediaMap[item.entity_key]?.coverUrl || item.cover_url || "";
                const isWish =
                  wishlistedKeys.has(item.entity_key) || item.wishlist_status === "wishlist";

                const mainHeading =
                  item.entity_type === "artist"
                    ? item.artist
                    : item.entity_type === "album"
                    ? item.album
                    : item.title;
                const subHeading =
                  item.entity_type === "artist"
                    ? item.scope === "local"
                      ? `${item.unheard_tracks} pistas sin escuchar`
                      : "Artista recomendado"
                    : item.artist;

                const cardAccent = getEntityAccent(item);
                const cardVars = getCardCssVars(cardAccent);
                const scorePct = Math.max(0, Math.min(100, Math.round(item.score)));
                const typeLabel =
                  item.badge_kind === "forgotten_gem"
                    ? "Joya olvidada"
                    : item.entity_type === "album"
                    ? "Álbum"
                    : item.entity_type === "artist"
                    ? "Artista"
                    : "Pista";

                return (
                  <article
                    key={item.entity_key}
                    className={`discover-card ${isCardActive ? "is-playing" : ""}`}
                    style={cardVars}
                  >
                    <div className="dts-bg-layer">
                      {item.scope === "local" && item.artwork_track_id ? (
                        <BackdropArt trackId={item.artwork_track_id} className="dts-bg-art" />
                      ) : extCover ? (
                        <img src={extCover} alt="" aria-hidden="true" className="dts-bg-art" />
                      ) : null}
                      <div className="dts-bg-scrim dts-card-scrim" />
                    </div>

                    <div className="dts-card-inner">
                      <div className="dts-card-head">
                        <div
                          className="dts-card-art-wrap"
                          onClick={() => handleOpenDrawer(item)}
                          title={
                            item.scope === "local"
                              ? "Ver detalle o reproducir"
                              : "Ver detalle o escuchar preview de 30s"
                          }
                        >
                          {item.scope === "local" && item.artwork_track_id ? (
                            <TrackArtwork
                              trackId={item.artwork_track_id}
                              size="sm"
                              pixelSize={72}
                              alt={`${item.artist} - ${mainHeading}`}
                              fallbackIcon={item.entity_type === "album" ? "disc" : "music"}
                            />
                          ) : extCover ? (
                            <img
                              src={extCover}
                              alt={mainHeading}
                              loading="lazy"
                              className="discover-card-ext-img"
                            />
                          ) : (
                            <div className="discover-card-ext-fallback">
                              {item.badge_kind === "forgotten_gem" ? (
                                <Sparkles size={24} />
                              ) : item.entity_type === "album" ? (
                                <Disc3 size={24} />
                              ) : item.entity_type === "artist" ? (
                                <Star size={24} />
                              ) : (
                                <Music size={24} />
                              )}
                            </div>
                          )}

                          <button
                            type="button"
                            className="dts-art-play-overlay"
                            onClick={(e) => {
                              e.stopPropagation();
                              handlePlayQueueItem(qTrack);
                            }}
                            title={
                              item.scope === "local"
                                ? "Reproducir desde tu librería"
                                : "Escuchar preview oficial de 30s"
                            }
                          >
                            {isCardActive && isPlaying ? <Pause size={18} /> : <Play size={18} />}
                          </button>
                        </div>

                        <div className="dts-card-title-col">
                          <div className="dts-card-topline">
                            <span className="dts-type-pill">
                              <span
                                className="dts-dot-sm"
                                style={{
                                  backgroundColor: cardAccent,
                                  boxShadow: `0 0 6px ${cardAccent}`,
                                }}
                              />
                              <span>{typeLabel}</span>
                            </span>

                            <span className="dts-score-badge" title="Afinidad combinada">
                              {scorePct}%
                            </span>
                          </div>

                          <div
                            className="discover-card-main-title"
                            title={mainHeading}
                            onClick={() => handleOpenDrawer(item)}
                          >
                            {mainHeading}
                          </div>

                          <div className="discover-card-sub-artist" title={subHeading}>
                            {subHeading}
                          </div>

                          <div className="dts-meta-badges">
                            {item.entity_type === "album" && item.total_tracks > 0 && (
                              <span className="dts-meta-badge">
                                {item.unheard_tracks}/{item.total_tracks} sin oír
                              </span>
                            )}
                            {item.album &&
                              item.entity_type === "track" &&
                              item.album.trim().toLowerCase() !==
                                item.title.trim().toLowerCase() && (
                                <span className="dts-meta-badge" title={item.album}>
                                  {item.album}
                                </span>
                              )}
                            {item.genre && <span className="dts-meta-badge">{item.genre}</span>}
                            {item.year ? <span className="dts-meta-badge">{item.year}</span> : null}
                            {item.scope === "external" && !item.genre && (
                              <span className="dts-meta-badge">Preview 30s</span>
                            )}
                          </div>
                        </div>
                      </div>

                      <div className="dts-affinity-bar-bg" title={`Afinidad: ${scorePct}%`}>
                        <div
                          className="dts-affinity-bar-fill"
                          style={{
                            width: `${scorePct}%`,
                            background: `linear-gradient(90deg, ${cardAccent}, ${hexToRgba(
                              cardAccent,
                              0.55
                            )})`,
                          }}
                        />
                      </div>

                      <div className="dts-reason-quote">
                        <p className="discover-reason-primary">{item.reason_primary}</p>
                        {item.reason_secondary && (
                          <p className="discover-reason-secondary">{item.reason_secondary}</p>
                        )}
                      </div>

                      {item.similar_to.length > 0 && (
                        <div className="discover-similar-chips">
                          {item.similar_to.slice(0, 3).map((seedName) => (
                            <span
                              key={seedName}
                              className="discover-sim-chip"
                              onClick={() => setSearchText(seedName)}
                              title={`Filtrar recomendaciones relacionadas con ${seedName}`}
                            >
                              {seedName}
                            </span>
                          ))}
                        </div>
                      )}

                      {item.scope === "external" && item.external_links && (
                        <div className="discover-store-links">
                          {item.external_links.bandcamp && (
                            <a
                              href={item.external_links.bandcamp}
                              target="_blank"
                              rel="noreferrer"
                              className="discover-store-pill lossless"
                              title="Buscar descarga FLAC oficial en Bandcamp"
                            >
                              Bandcamp
                            </a>
                          )}
                          {item.external_links.qobuz_store && (
                            <a
                              href={item.external_links.qobuz_store}
                              target="_blank"
                              rel="noreferrer"
                              className="discover-store-pill lossless"
                              title="Buscar descarga Hi-Res/FLAC oficial en Qobuz Store"
                            >
                              Qobuz FLAC
                            </a>
                          )}
                          {item.external_links.deezer && (
                            <a
                              href={item.external_links.deezer}
                              target="_blank"
                              rel="noreferrer"
                              className="discover-store-pill"
                            >
                              Deezer
                            </a>
                          )}
                          {item.external_links.youtube_music && (
                            <a
                              href={item.external_links.youtube_music}
                              target="_blank"
                              rel="noreferrer"
                              className="discover-store-pill"
                            >
                              YT Music
                            </a>
                          )}
                        </div>
                      )}

                      <div className="discover-card-footer">
                        <div className="discover-card-actions">
                          {(item.entity_type === "album" || item.entity_type === "artist") && (
                            <button
                              type="button"
                              className="discover-icon-btn"
                              onClick={() => handleOpenDrawer(item)}
                              title="Ver todas las pistas y escuchar previews"
                            >
                              <ListMusic size={12} />
                              <span>Pistas</span>
                            </button>
                          )}

                          {item.scope === "local" ? (
                            item.entity_type === "track" && item.representative_track_id && (
                              <PlexStarRating
                                trackId={item.representative_track_id}
                                rating={item.user_rating}
                                size="sm"
                                showValue={false}
                              />
                            )
                          ) : (
                            <button
                              type="button"
                              className={`discover-icon-btn ${isWish ? "is-wishlisted" : ""}`}
                              onClick={() =>
                                handleFeedback(item, isWish ? "clear" : "wishlist")
                              }
                              title={
                                isWish
                                  ? "Quitar de tu Wishlist"
                                  : "Guardar en Wishlist de adquisición"
                              }
                            >
                              {isWish ? <Check size={12} /> : <BookmarkPlus size={12} />}
                              <span>{isWish ? "Wishlist" : "+ Wishlist"}</span>
                            </button>
                          )}
                        </div>

                        <div style={{ display: "flex", gap: "0.25rem" }}>
                          <button
                            type="button"
                            className={`discover-icon-btn ${
                              advisorExplainMap[item.entity_key] ? "is-wishlisted" : ""
                            }`}
                            disabled={Boolean(advisorLoadingMap[item.entity_key])}
                            onClick={() =>
                              handleRequestExplain(
                                item,
                                Boolean(advisorExplainMap[item.entity_key])
                              )
                            }
                            title="Explicar con LM Studio por qué encaja con tus gustos"
                          >
                            {advisorLoadingMap[item.entity_key] ? (
                              <Loader2 size={12} className="animate-spin" />
                            ) : (
                              <Sparkles size={12} />
                            )}
                            <span>¿Por qué?</span>
                          </button>
                          <button
                            type="button"
                            className="discover-icon-btn"
                            onClick={() => handleFeedback(item, "snoozed")}
                            title="Posponer recomendación durante 30 días"
                          >
                            <Clock size={12} />
                          </button>
                          <button
                            type="button"
                            className="discover-icon-btn"
                            onClick={() => handleFeedback(item, "dismissed")}
                            title="Descartar permanentemente"
                          >
                            <EyeOff size={12} />
                          </button>
                        </div>
                      </div>

                      {(advisorExplainMap[item.entity_key] || advisorErrorMap[item.entity_key]) && (
                        <div className="discover-card-advisor-box">
                          <div className="discover-card-advisor-head">
                            <span className="discover-card-advisor-headline">
                              {advisorExplainMap[item.entity_key]?.headline || "Aviso del asesor IA"}
                            </span>
                            <button
                              type="button"
                              className="discover-icon-btn"
                              onClick={() => {
                                setAdvisorExplainMap((prev) => {
                                  const next = { ...prev };
                                  delete next[item.entity_key];
                                  return next;
                                });
                                setAdvisorErrorMap((prev) => {
                                  const next = { ...prev };
                                  delete next[item.entity_key];
                                  return next;
                                });
                              }}
                              title="Ocultar explicación"
                            >
                              <X size={11} />
                            </button>
                          </div>
                          {advisorErrorMap[item.entity_key] ? (
                            <div className="discover-advisor-error">
                              {advisorErrorMap[item.entity_key]}
                            </div>
                          ) : advisorExplainMap[item.entity_key] ? (
                            <>
                              <p className="discover-card-advisor-text">
                                {advisorExplainMap[item.entity_key].explanation}
                              </p>
                              {advisorExplainMap[item.entity_key].connection_points.length > 0 && (
                                <div className="discover-card-advisor-chips">
                                  {advisorExplainMap[item.entity_key].connection_points.map((pt) => (
                                    <span key={pt} className="discover-card-advisor-chip">
                                      {pt}
                                    </span>
                                  ))}
                                </div>
                              )}
                              {advisorExplainMap[item.entity_key].listening_tip && (
                                <p className="discover-card-advisor-tip">
                                  💡 {advisorExplainMap[item.entity_key].listening_tip}
                                </p>
                              )}
                            </>
                          ) : null}
                        </div>
                      )}
                    </div>
                  </article>
                );
              })}
            </div>
          )
        }
          </>
        ) : (
          /* =================================================================
             VISTA 3: WISHLIST Y RECONCILIACIÓN DE AUTO-INGESTA
             ================================================================= */
          <section className="discover-wishlist-section">
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: "0.8rem",
                flexWrap: "wrap",
              }}
            >
              <div style={{ display: "flex", gap: "0.55rem", alignItems: "center", flexWrap: "wrap" }}>
                <span className="discover-kpi-pill">
                  Pendientes de adquirir: <strong>{wishlistCounts.pending}</strong>
                </span>
                <span className="discover-kpi-pill">
                  Ya detectados en tu librería: <strong>{wishlistCounts.acquired}</strong>
                </span>
                {wishlistCounts.newlyReconciled > 0 && (
                  <span
                    className="discover-kpi-pill"
                    style={{ borderColor: "rgba(16, 185, 129, 0.5)", color: "#6ee7b7" }}
                  >
                    ¡{wishlistCounts.newlyReconciled} incorporados automáticamente!
                  </span>
                )}
              </div>

              <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="disc-btn disc-btn-primary disc-btn-sm"
                  onClick={async () => {
                    const res = await apiClient.reconcileRecommendationsWishlist();
                    setWishlistItems(res.items);
                    setWishlistCounts({
                      pending: res.wishlist_count,
                      acquired: res.acquired_count,
                      newlyReconciled: res.newly_reconciled,
                    });
                  }}
                >
                  <RefreshCw size={13} />
                  <span>Comprobar archivos nuevos en librería</span>
                </button>

                <button
                  type="button"
                  className="disc-btn disc-btn-sm"
                  onClick={onNavigateToProcessing}
                  title="Ir al Pipeline Unificado para escanear e ingestar música nueva"
                >
                  <FolderSync size={13} />
                  <span>Escanear carpeta (Pipeline)</span>
                </button>

                {wishlistItems.length > 0 && (
                  <button
                    type="button"
                    className="disc-btn disc-btn-sm"
                    onClick={handleExportWishlistJson}
                  >
                    <Download size={13} />
                    <span>Exportar JSON</span>
                  </button>
                )}
              </div>
            </div>

            {loadingWishlist ? (
              <div className="discover-empty-state">
                <Loader2 size={24} className="animate-spin text-sky-400" />
                <span>Comprobando Wishlist contra tu biblioteca local...</span>
              </div>
            ) : wishlistItems.length === 0 ? (
              <div className="discover-empty-state">
                <Bookmark size={30} className="text-slate-500" />
                <strong>Tu Wishlist está vacía</strong>
                <span>
                  En la vista <em>Fuera de mi librería</em>, pulsa <strong>+ Wishlist</strong> en
                  cualquier artista, álbum o canción. Cuando añadas esos FLAC a tu biblioteca, se
                  marcarán automáticamente como disponibles aquí.
                </span>
              </div>
            ) : (
              <div className="discover-wishlist-list">
                {wishlistItems.map((w) => {
                  const isAcquired = w.status === "acquired";
                  const qItem: PlayableQueueTrack = {
                    queueKey: `wish::${w.entity_key}`,
                    scope: isAcquired && w.local_track_id ? "local" : "external",
                    artist: w.artist,
                    title: w.title || w.album || w.artist,
                    album: w.album,
                    durationSec: isAcquired ? 0 : 30,
                    localTrackId: w.local_track_id,
                    artworkTrackId: w.artwork_track_id,
                    coverUrl: w.cover_url,
                    externalLinks: w.external_links,
                  };

                  return (
                    <div
                      key={w.entity_key}
                      className={`discover-wishlist-row ${isAcquired ? "is-acquired" : ""}`}
                    >
                      <div className="discover-wishlist-left">
                        <div className="discover-wishlist-thumb">
                          {w.artwork_track_id ? (
                            <TrackArtwork
                              trackId={w.artwork_track_id}
                              size="sm"
                              pixelSize={48}
                            />
                          ) : w.cover_url ? (
                            <img src={w.cover_url} alt={w.artist} />
                          ) : (
                            <Disc3 size={22} className="text-slate-500" />
                          )}
                        </div>

                        <div style={{ minWidth: 0 }}>
                          <div style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                            <strong style={{ fontSize: "0.88rem" }}>
                              {w.entity_type === "artist"
                                ? w.artist
                                : w.entity_type === "album"
                                ? `${w.artist} — ${w.album}`
                                : `${w.artist} — ${w.title}`}
                            </strong>
                            <span
                              className="discover-kpi-pill"
                              style={
                                isAcquired
                                  ? {
                                      borderColor: "rgba(16, 185, 129, 0.5)",
                                      color: "#6ee7b7",
                                    }
                                  : undefined
                              }
                            >
                              {isAcquired ? "✓ Ya en tu librería" : w.entity_type.toUpperCase()}
                            </span>
                          </div>
                          {w.reason_summary && (
                            <div style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>
                              {w.reason_summary}
                            </div>
                          )}
                        </div>
                      </div>

                      <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", flexWrap: "wrap" }}>
                        <button
                          type="button"
                          className="discover-icon-btn"
                          onClick={() => handlePlayQueueItem(qItem, [qItem])}
                        >
                          <Play size={12} />
                          <span>{isAcquired ? "Reproducir local" : "Preview 30s"}</span>
                        </button>

                        {!isAcquired && w.external_links && (
                          <div className="discover-store-links">
                            {w.external_links.bandcamp && (
                              <a
                                href={w.external_links.bandcamp}
                                target="_blank"
                                rel="noreferrer"
                                className="discover-store-pill lossless"
                              >
                                Bandcamp <ExternalLink size={10} />
                              </a>
                            )}
                            {w.external_links.qobuz_store && (
                              <a
                                href={w.external_links.qobuz_store}
                                target="_blank"
                                rel="noreferrer"
                                className="discover-store-pill lossless"
                              >
                                Qobuz Store <ExternalLink size={10} />
                              </a>
                            )}
                            {w.external_links.sevendigital && (
                              <a
                                href={w.external_links.sevendigital}
                                target="_blank"
                                rel="noreferrer"
                                className="discover-store-pill lossless"
                              >
                                7digital <ExternalLink size={10} />
                              </a>
                            )}
                          </div>
                        )}

                        <button
                          type="button"
                          className="discover-icon-btn"
                          title="Eliminar de Wishlist"
                          onClick={async () => {
                            await apiClient.saveRecommendationFeedback({
                              entity_type: w.entity_type,
                              status: "clear",
                              artist: w.artist,
                              title: w.title,
                              album: w.album,
                              entity_key: w.entity_key,
                            });
                            loadWishlist();
                          }}
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        )}
      </div>

      {/* Drawer Lateral de Álbum / Artista / Pista */}
      <DiscoverEntityDrawer
        card={drawerCard}
        detail={drawerDetail}
        loading={drawerLoading}
        activeQueueKey={activeTrack?.queueKey || null}
        isPlaying={isPlaying}
        onClose={() => setDrawerCard(null)}
        onPlayTrack={handlePlayQueueItem}
        onAddToWishlist={handleDrawerAddWishlist}
        wishlistedKeys={wishlistedKeys}
        advisorExplain={drawerCard ? advisorExplainMap[drawerCard.entity_key] || null : null}
        advisorLoading={drawerCard ? Boolean(advisorLoadingMap[drawerCard.entity_key]) : false}
        advisorError={drawerCard ? advisorErrorMap[drawerCard.entity_key] || null : null}
        onRequestExplain={handleRequestExplain}
      />
    </div>
  );
};
