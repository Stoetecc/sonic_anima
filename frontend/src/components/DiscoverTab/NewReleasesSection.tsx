import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BookmarkPlus,
  Calendar,
  Check,
  ChevronRight,
  Clock,
  Disc3,
  EyeOff,
  Flame,
  ListMusic,
  Loader2,
  Music,
  Pause,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Square,
  X,
} from "lucide-react";
import { apiClient } from "../../api/client";
import {
  NewReleaseItem,
  NewReleasesListResponse,
  NewReleasesRecordTypes,
  NewReleasesSortBy,
  NewReleasesSourceFilter,
  NewReleasesSyncStatusResponse,
  NewReleasesTabMode,
  RecommendationCardItem,
  RecommendationSeedWindow,
} from "../../types";
import { PlexStarRating } from "../common/PlexStarRating";
import { TrackArtwork } from "../common/TrackArtwork";
import { BackdropArt, hexToRgba } from "../LyricsTab/macroThemeVisuals";
import { PlayableQueueTrack } from "./DiscoverEntityDrawer";

interface NewReleasesSectionProps {
  seedWindow: RecommendationSeedWindow;
  onSeedWindowChange: (win: RecommendationSeedWindow) => void;
  wishlistedKeys: Set<string>;
  resolvedMediaMap: Record<string, { coverUrl: string; previewUrl: string }>;
  onResolvedMedia: (entityKey: string, coverUrl: string, previewUrl: string) => void;
  activeQueueKey: string | null;
  isPlaying: boolean;
  onPlayQueueItem: (target: PlayableQueueTrack, customQueue?: PlayableQueueTrack[]) => void;
  onOpenDrawer: (card: RecommendationCardItem) => void;
  onFeedback: (
    card: RecommendationCardItem,
    status: "wishlist" | "dismissed" | "snoozed" | "clear"
  ) => Promise<void>;
  onExposePlayableQueue?: (queue: PlayableQueueTrack[]) => void;
  onCountsChange?: (outNow: number, comingSoon: number) => void;
}

const MONTHS_SHORT_ES = [
  "ene",
  "feb",
  "mar",
  "abr",
  "may",
  "jun",
  "jul",
  "ago",
  "sep",
  "oct",
  "nov",
  "dic",
];

function formatReleaseDateHuman(isoDate: string): string {
  if (!isoDate) return "";
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(isoDate.trim());
  if (!m) return isoDate;
  const year = Number(m[1]);
  const monthIdx = Number(m[2]) - 1;
  const day = Number(m[3]);
  if (monthIdx < 0 || monthIdx > 11) return isoDate;
  return `${day} ${MONTHS_SHORT_ES[monthIdx]} ${year}`;
}

function getRecordTypeAccent(rtype: "album" | "ep" | "single", isUpcoming: boolean): string {
  if (isUpcoming) return "#f59e0b";
  if (rtype === "album") return "#f43f5e";
  if (rtype === "ep") return "#a855f7";
  return "#38bdf8";
}

function getRecordTypeLabel(rtype: "album" | "ep" | "single"): string {
  if (rtype === "album") return "Álbum";
  if (rtype === "ep") return "EP";
  return "Single";
}

export function newReleaseToCardItem(item: NewReleaseItem): RecommendationCardItem {
  const yearNum = item.release_date ? Number(item.release_date.slice(0, 4)) || null : null;
  return {
    entity_key: item.entity_key,
    scope: item.scope,
    entity_type: item.entity_type,
    badge_kind: item.release_status === "coming_soon" ? "coming_soon" : "new_release",
    artist: item.artist,
    title: item.entity_type === "track" ? item.title : "",
    album: item.album,
    genre: "",
    year: yearNum,
    duration_sec: 0,
    score: item.score,
    social_score: item.score,
    acoustic_score: 0,
    reason_primary: item.reason_primary,
    reason_secondary: item.reason_secondary,
    similar_to: item.similar_to,
    artwork_track_id: item.artwork_track_id ?? null,
    cover_url: item.cover_url,
    preview_url: item.preview_url,
    representative_track_id: item.representative_track_id ?? null,
    track_ids: item.track_ids,
    total_tracks: item.track_count,
    unheard_tracks: 0,
    user_play_count: item.user_play_count,
    plex_view_count: 0,
    user_rating: item.user_rating,
    last_played_at: null,
    wishlist_status: item.wishlist_status,
    external_links: item.external_links,
  };
}

export const NewReleasesSection: React.FC<NewReleasesSectionProps> = ({
  seedWindow,
  onSeedWindowChange,
  wishlistedKeys,
  resolvedMediaMap,
  onResolvedMedia,
  activeQueueKey,
  isPlaying,
  onPlayQueueItem,
  onOpenDrawer,
  onFeedback,
  onExposePlayableQueue,
  onCountsChange,
}) => {
  const [releaseTab, setReleaseTab] = useState<NewReleasesTabMode>("out_now");
  const [sourceFilter, setSourceFilter] = useState<NewReleasesSourceFilter>("all");
  const [recordTypes, setRecordTypes] = useState<NewReleasesRecordTypes>("all");
  const [recencyDays, setRecencyDays] = useState<number>(120);
  const [sortBy, setSortBy] = useState<NewReleasesSortBy>("release_date");
  const [hideInLibrary, setHideInLibrary] = useState<boolean>(false);
  const [forceRefresh, setForceRefresh] = useState<boolean>(false);
  const [searchText, setSearchText] = useState<string>("");
  const [debouncedSearch, setDebouncedSearch] = useState<string>("");

  const [data, setData] = useState<NewReleasesListResponse | null>(null);
  const [syncStatus, setSyncStatus] = useState<NewReleasesSyncStatusResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const autoTriggeredSyncRef = useRef<boolean>(false);
  const lastSavedCountRef = useRef<number>(0);
  const wasRunningRef = useRef<boolean>(false);

  useEffect(() => {
    const t = setTimeout(() => setDebouncedSearch(searchText.trim()), 240);
    return () => clearTimeout(t);
  }, [searchText]);

  const newReleasesAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      newReleasesAbortRef.current?.abort();
    };
  }, []);

  const loadNewReleases = useCallback(async () => {
    newReleasesAbortRef.current?.abort();
    const controller = new AbortController();
    newReleasesAbortRef.current = controller;

    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.fetchNewReleases(
        {
          release_tab: releaseTab,
          source_filter: sourceFilter,
          record_types: recordTypes,
          recency_days: recencyDays,
          sort_by: sortBy,
          seed_window: seedWindow,
          hide_in_library: hideInLibrary,
          search: debouncedSearch,
          limit: 96,
        },
        { signal: controller.signal }
      );
      if (controller.signal.aborted) return;
      setData(res);
      setSyncStatus(res.sync_status);
      onCountsChange?.(res.out_now_count, res.coming_soon_count);

      // Si nunca se ha escaneado ningún artista todavía, disparar escaneo inicial automático
      if (
        !autoTriggeredSyncRef.current &&
        res.sync_status.artists_checked === 0 &&
        !res.sync_status.is_running &&
        res.candidate_artists_count > 0
      ) {
        autoTriggeredSyncRef.current = true;
        apiClient
          .startNewReleasesSync({
            seed_window: seedWindow,
            max_artists: 90,
            force_refresh: false,
          })
          .then((st) => setSyncStatus(st))
          .catch(() => {});
      }
    } catch (err) {
      if (controller.signal.aborted || (err instanceof Error && err.name === "AbortError")) return;
      setError(err instanceof Error ? err.message : "Error cargando nuevos lanzamientos");
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }, [
    releaseTab,
    sourceFilter,
    recordTypes,
    recencyDays,
    sortBy,
    seedWindow,
    hideInLibrary,
    debouncedSearch,
    onCountsChange,
  ]);

  useEffect(() => {
    loadNewReleases();
  }, [loadNewReleases]);

  // Polling reactivo mientras el escáner de New Releases está activo
  useEffect(() => {
    if (!syncStatus?.is_running) {
      if (wasRunningRef.current) {
        wasRunningRef.current = false;
        loadNewReleases();
      }
      return;
    }

    wasRunningRef.current = true;
    let cancelled = false;
    const timer = setInterval(async () => {
      try {
        const st = await apiClient.fetchNewReleasesSyncStatus();
        if (cancelled) return;
        setSyncStatus(st);
        if (
          st.releases_saved > lastSavedCountRef.current ||
          (!st.is_running && st.state === "COMPLETED")
        ) {
          lastSavedCountRef.current = st.releases_saved;
          loadNewReleases();
        }
      } catch {
        // continuar silenciosamente
      }
    }, 1500);

    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [syncStatus?.is_running, loadNewReleases]);

  // Prefetch suave de portadas faltantes para las primeras tarjetas visibles
  useEffect(() => {
    if (!data?.items?.length) return;
    let aborted = false;
    const missingCover = data.items
      .filter(
        (it) =>
          !it.in_library &&
          !it.cover_url &&
          !resolvedMediaMap[it.entity_key]?.coverUrl
      )
      .slice(0, 12);

    if (missingCover.length === 0) return;

    (async () => {
      for (const it of missingCover) {
        if (aborted) break;
        try {
          const res = await apiClient.resolveExternalPreview({
            entity_type: it.entity_type,
            artist: it.artist,
            title: it.entity_type === "track" ? it.title : "",
            album: it.album,
          });
          if (aborted) break;
          if (res.cover_url || res.preview_url) {
            onResolvedMedia(it.entity_key, res.cover_url, res.preview_url);
          }
        } catch {
          // ignorar
        }
      }
    })();

    return () => {
      aborted = true;
    };
  }, [data?.items]); // eslint-disable-line react-hooks/exhaustive-deps

  const itemToQueueTrack = useCallback(
    (item: NewReleaseItem): PlayableQueueTrack => {
      const media = resolvedMediaMap[item.entity_key];
      const isLocal = item.in_library && Boolean(item.representative_track_id);
      return {
        queueKey: `nr::${item.scope}::${item.entity_key}`,
        scope: isLocal ? "local" : "external",
        artist: item.artist,
        title: item.entity_type === "track" ? item.title : item.album,
        album: item.album,
        durationSec: isLocal ? 0 : 30,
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

  const playableQueue = useMemo(() => {
    if (!data?.items?.length) return [];
    return data.items
      .filter((it) => it.release_status === "out_now" || Boolean(it.preview_url))
      .map(itemToQueueTrack);
  }, [data?.items, itemToQueueTrack]);

  useEffect(() => {
    onExposePlayableQueue?.(playableQueue);
  }, [playableQueue, onExposePlayableQueue]);

  const handleStartSync = async () => {
    try {
      lastSavedCountRef.current = 0;
      const st = await apiClient.startNewReleasesSync({
        seed_window: seedWindow,
        max_artists: 100,
        force_refresh: forceRefresh,
      });
      setSyncStatus(st);
    } catch (err) {
      setError(err instanceof Error ? err.message : "No se pudo actualizar New Releases");
    }
  };

  const handleItemFeedback = async (
    item: NewReleaseItem,
    status: "wishlist" | "dismissed" | "snoozed" | "clear"
  ) => {
    const card = newReleaseToCardItem(item);
    await onFeedback(card, status);
    if (status === "dismissed" || status === "snoozed") {
      setData((prev) =>
        prev
          ? {
              ...prev,
              items: prev.items.filter((x) => x.entity_key !== item.entity_key),
              coming_soon_preview: prev.coming_soon_preview.filter(
                (x) => x.entity_key !== item.entity_key
              ),
            }
          : prev
      );
    } else {
      const nextWish = status === "clear" ? null : status;
      setData((prev) =>
        prev
          ? {
              ...prev,
              items: prev.items.map((x) =>
                x.entity_key === item.entity_key ? { ...x, wishlist_status: nextWish } : x
              ),
              coming_soon_preview: prev.coming_soon_preview.map((x) =>
                x.entity_key === item.entity_key ? { ...x, wishlist_status: nextWish } : x
              ),
            }
          : prev
      );
    }
  };

  const isScanning = Boolean(syncStatus?.is_running);
  const outNowCount = data?.out_now_count ?? syncStatus?.out_now_cached ?? 0;
  const comingSoonCount = data?.coming_soon_count ?? syncStatus?.upcoming_cached ?? 0;
  const showComingSoonSidebar =
    releaseTab === "out_now" && (data?.coming_soon_preview?.length ?? 0) > 0;

  return (
    <div className="nr-section-root">
      {/* Cabecera de Pestañas Out Now / Coming Soon + Sincronización */}
      <section className="nr-header-deck">
        <div className="nr-tabs-and-sync-row">
          <div className="nr-mode-tabs" role="tablist" aria-label="Estado de lanzamiento">
            <button
              type="button"
              role="tab"
              aria-selected={releaseTab === "out_now"}
              className={`nr-mode-tab ${releaseTab === "out_now" ? "active out-now" : ""}`}
              onClick={() => setReleaseTab("out_now")}
            >
              <Flame size={15} />
              <span>Out Now</span>
              <span className="nr-mode-count">{outNowCount}</span>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={releaseTab === "coming_soon"}
              className={`nr-mode-tab ${releaseTab === "coming_soon" ? "active coming-soon" : ""}`}
              onClick={() => setReleaseTab("coming_soon")}
            >
              <Calendar size={15} />
              <span>Coming Soon</span>
              <span className="nr-mode-count">{comingSoonCount}</span>
            </button>
          </div>

          <div className="nr-sync-controls">
            {syncStatus && !isScanning && syncStatus.artists_checked > 0 && (
              <span className="discover-kpi-pill">
                Artistas rastreados: <strong>{syncStatus.artists_checked}</strong>
              </span>
            )}

            {!isScanning ? (
              <>
                <label
                  className="dts-chk-pill"
                  title="Volver a consultar todos tus artistas aunque se hayan revisado en las últimas 24h"
                >
                  <input
                    type="checkbox"
                    checked={forceRefresh}
                    onChange={(e) => setForceRefresh(e.target.checked)}
                  />
                  <span>Forzar revisión</span>
                </label>

                <button
                  type="button"
                  className="disc-btn disc-btn-rose disc-btn-sm"
                  onClick={handleStartSync}
                >
                  <RefreshCw size={13} />
                  <span>Buscar nuevos lanzamientos</span>
                </button>
              </>
            ) : (
              <>
                <span className="dts-phase-chip is-running">
                  ESCANEANDO ({syncStatus?.processed ?? 0}/{syncStatus?.total ?? 0})
                </span>
                <span className="nr-scanning-artist" title={syncStatus?.current_artist}>
                  {syncStatus?.current_artist || "Consultando lanzamientos..."}
                </span>
                <button
                  type="button"
                  className="disc-btn disc-btn-sm"
                  onClick={() => apiClient.stopNewReleasesSync().then(setSyncStatus)}
                >
                  <Square size={12} />
                  <span>Detener</span>
                </button>
              </>
            )}
          </div>
        </div>

        {isScanning && (
          <div className="discover-sync-progress-track">
            <div
              className="discover-sync-progress-fill nr-progress-fill"
              style={{ width: `${Math.min(100, syncStatus?.progress_pct ?? 5)}%` }}
            />
          </div>
        )}

        {/* Fila de Filtros estilo Last.fm ("Recommended For You" + Formato + Orden) */}
        <div className="discover-filters-row nr-filters-row">
          <label className="discover-filter-group">
            <span>Recomendaciones:</span>
            <select
              className="discover-select"
              value={sourceFilter}
              onChange={(e) => setSourceFilter(e.target.value as NewReleasesSourceFilter)}
            >
              <option value="all">Recommended For You (Todo)</option>
              <option value="scrobbled">Solo artistas que escucho</option>
              <option value="similar">Descubrimiento (Artistas similares)</option>
            </select>
          </label>

          <label className="discover-filter-group">
            <span>Formato:</span>
            <select
              className="discover-select"
              value={recordTypes}
              onChange={(e) => setRecordTypes(e.target.value as NewReleasesRecordTypes)}
            >
              <option value="all">Álbumes, EPs y Singles</option>
              <option value="albums_eps">Álbumes y EPs</option>
              <option value="albums">Solo Álbumes (LP)</option>
              <option value="singles">Solo Singles</option>
            </select>
          </label>

          {releaseTab === "out_now" && (
            <label className="discover-filter-group">
              <span>Periodo:</span>
              <select
                className="discover-select"
                value={recencyDays}
                onChange={(e) => setRecencyDays(Number(e.target.value))}
              >
                <option value={30}>Últimos 30 días</option>
                <option value={120}>Últimos 4 meses</option>
                <option value={180}>Últimos 6 meses</option>
                <option value={365}>Último año</option>
              </select>
            </label>
          )}

          <label className="discover-filter-group">
            <span>Orden:</span>
            <select
              className="discover-select"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as NewReleasesSortBy)}
            >
              <option value="release_date">
                {releaseTab === "coming_soon" ? "Fecha más próxima" : "Fecha de lanzamiento"}
              </option>
              <option value="affinity">Mayor afinidad</option>
            </select>
          </label>

          <label className="discover-filter-group">
            <span>Basado en:</span>
            <select
              className="discover-select"
              value={seedWindow}
              onChange={(e) => onSeedWindowChange(e.target.value as RecommendationSeedWindow)}
            >
              <option value="30d">Últimos 30 días</option>
              <option value="90d">Últimos 3 meses</option>
              <option value="180d">Últimos 6 meses</option>
              <option value="365d">Último año</option>
              <option value="all">Todo el historial Last.fm</option>
              <option value="plex_favorites">Solo mis 4★–5★ de Plex</option>
            </select>
          </label>

          {releaseTab === "out_now" && (
            <label className="discover-filter-group" style={{ cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={hideInLibrary}
                onChange={(e) => setHideInLibrary(e.target.checked)}
              />
              <span>Ocultar ya en librería</span>
            </label>
          )}

          <div className="discover-search-wrap">
            <Search size={14} />
            <input
              type="text"
              className="discover-search-input"
              placeholder="Filtrar lanzamiento o artista..."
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
      </section>

      {error && (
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
          {error}
        </div>
      )}

      {/* Cuerpo Principal: Cuadrícula + Sidebar "Coming Soon" al estilo Last.fm */}
      {loading && !data ? (
        <div className="discover-empty-state">
          <Loader2 size={28} className="animate-spin text-rose-400" />
          <span>Cargando lanzamientos recomendados para tu perfil...</span>
        </div>
      ) : !data || data.items.length === 0 ? (
        <div className="discover-empty-state">
          {isScanning ? (
            <>
              <Loader2 size={28} className="animate-spin text-rose-400" />
              <strong>Buscando lanzamientos recientes y próximos de tus artistas...</strong>
              <span>
                Consultando catálogos oficiales ({syncStatus?.processed ?? 0}/
                {syncStatus?.total ?? 0}). Los álbumes aparecerán aquí en tiempo real.
              </span>
            </>
          ) : (
            <>
              <Calendar size={32} className="text-slate-500" />
              <strong>
                {releaseTab === "coming_soon"
                  ? "No se han detectado próximos lanzamientos confirmados con los filtros actuales"
                  : "No hay lanzamientos recientes que coincidan con los filtros actuales"}
              </strong>
              <span>
                {sourceFilter === "similar" && (data?.candidate_artists_count ?? 0) < 15
                  ? "Sincroniza el Grafo Last.fm arriba a la derecha para ampliar los artistas similares rastreados, o pulsa Buscar nuevos lanzamientos."
                  : "Prueba a ampliar el periodo temporal o pulsa Buscar nuevos lanzamientos para refrescar el catálogo."}
              </span>
              <button
                type="button"
                className="disc-btn disc-btn-rose"
                onClick={handleStartSync}
              >
                <RefreshCw size={14} />
                <span>Buscar nuevos lanzamientos ahora</span>
              </button>
            </>
          )}
        </div>
      ) : (
        <div className={`nr-content-layout ${showComingSoonSidebar ? "with-sidebar" : ""}`}>
          {/* Cuadrícula de Portadas estilo Last.fm New Releases */}
          <div className="nr-releases-grid">
            {data.items.map((item) => {
              const cardItem = newReleaseToCardItem(item);
              const qTrack = itemToQueueTrack(item);
              const isCardActive = activeQueueKey === qTrack.queueKey;
              const extCover =
                resolvedMediaMap[item.entity_key]?.coverUrl || item.cover_url || "";
              const isWish =
                wishlistedKeys.has(item.entity_key) || item.wishlist_status === "wishlist";
              const isUpcoming = item.release_status === "coming_soon";
              const accent = getRecordTypeAccent(item.record_type, isUpcoming);
              const formattedDate = formatReleaseDateHuman(item.release_date);

              return (
                <article
                  key={item.entity_key}
                  className={`nr-release-card ${isCardActive ? "is-playing" : ""}`}
                  style={
                    {
                      "--nr-accent": accent,
                      "--nr-border": hexToRgba(accent, 0.28),
                      "--nr-border-hover": hexToRgba(accent, 0.62),
                      "--nr-glow": hexToRgba(accent, 0.2),
                      "--nr-pill-bg": hexToRgba(accent, 0.16),
                      "--nr-pill-border": hexToRgba(accent, 0.44),
                    } as React.CSSProperties
                  }
                >
                  <div className="dts-bg-layer">
                    {item.in_library && item.artwork_track_id ? (
                      <BackdropArt trackId={item.artwork_track_id} className="dts-bg-art" />
                    ) : extCover ? (
                      <img src={extCover} alt="" aria-hidden="true" className="dts-bg-art" />
                    ) : null}
                    <div className="dts-bg-scrim dts-card-scrim" />
                  </div>

                  <div className="nr-card-inner">
                    {/* Portada cuadrada estilo álbum */}
                    <div
                      className="nr-cover-square"
                      onClick={() => onOpenDrawer(cardItem)}
                      title="Ver tracklist y detalles del lanzamiento"
                    >
                      {item.in_library && item.artwork_track_id ? (
                        <TrackArtwork
                          trackId={item.artwork_track_id}
                          size="md"
                          pixelSize={220}
                          alt={`${item.artist} - ${item.album}`}
                          fallbackIcon="disc"
                        />
                      ) : extCover ? (
                        <img
                          src={extCover}
                          alt={`${item.artist} - ${item.album}`}
                          loading="lazy"
                          className="nr-cover-img"
                        />
                      ) : (
                        <div className="nr-cover-fallback">
                          {item.record_type === "single" ? (
                            <Music size={38} />
                          ) : (
                            <Disc3 size={40} />
                          )}
                        </div>
                      )}

                      <div className="nr-cover-top-badges">
                        <span className="nr-format-pill">
                          {getRecordTypeLabel(item.record_type)}
                        </span>
                        {item.in_library ? (
                          <span className="nr-library-pill">✓ En librería</span>
                        ) : isUpcoming ? (
                          <span className="nr-upcoming-pill">
                            {item.days_from_today === 1
                              ? "Mañana"
                              : `En ${item.days_from_today}d`}
                          </span>
                        ) : null}
                      </div>

                      {(!isUpcoming || Boolean(item.preview_url)) && (
                        <button
                          type="button"
                          className="nr-cover-play-btn"
                          onClick={(e) => {
                            e.stopPropagation();
                            onPlayQueueItem(qTrack, playableQueue);
                          }}
                          title={
                            item.in_library
                              ? "Reproducir desde tu librería"
                              : "Escuchar preview oficial de 30s"
                          }
                        >
                          {isCardActive && isPlaying ? (
                            <Pause size={20} />
                          ) : (
                            <Play size={20} />
                          )}
                        </button>
                      )}
                    </div>

                    {/* Metadatos principales: Título, Artista, Fecha exacta y Motivo Last.fm */}
                    <div className="nr-card-meta">
                      <h3
                        className="nr-release-title"
                        title={item.album}
                        onClick={() => onOpenDrawer(cardItem)}
                      >
                        {item.album}
                      </h3>
                      <div className="nr-release-artist" title={item.artist}>
                        {item.artist}
                      </div>
                      <div className="nr-release-date-row">
                        <span className="nr-release-date">{formattedDate}</span>
                        {item.track_count > 1 && (
                          <span className="nr-track-count">{item.track_count} pistas</span>
                        )}
                      </div>
                    </div>

                    <div className="nr-reason-box">
                      <p className="nr-reason-text">{item.reason_primary}</p>
                      {item.similar_to.length > 0 && item.origin === "similar" && (
                        <div className="discover-similar-chips" style={{ marginTop: "0.22rem" }}>
                          {item.similar_to.slice(0, 3).map((seed) => (
                            <span
                              key={seed}
                              className="discover-sim-chip"
                              onClick={() => setSearchText(seed)}
                              title={`Filtrar lanzamientos relacionados con ${seed}`}
                            >
                              {seed}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>

                    {/* Enlaces Lossless rápidos si no está en la librería */}
                    {!item.in_library && item.external_links && (
                      <div className="discover-store-links">
                        {item.external_links.bandcamp && (
                          <a
                            href={item.external_links.bandcamp}
                            target="_blank"
                            rel="noreferrer"
                            className="discover-store-pill lossless"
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
                      </div>
                    )}

                    {/* Pie de Acciones */}
                    <div className="discover-card-footer">
                      <div className="discover-card-actions">
                        <button
                          type="button"
                          className="discover-icon-btn"
                          onClick={() => onOpenDrawer(cardItem)}
                          title="Ver tracklist y detalles"
                        >
                          <ListMusic size={12} />
                          <span>Pistas</span>
                        </button>

                        {item.in_library ? (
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
                              handleItemFeedback(item, isWish ? "clear" : "wishlist")
                            }
                            title={
                              isWish
                                ? "Quitar de tu Wishlist"
                                : "Guardar lanzamiento en tu Wishlist"
                            }
                          >
                            {isWish ? <Check size={12} /> : <BookmarkPlus size={12} />}
                            <span>{isWish ? "Wishlist" : "+ Wishlist"}</span>
                          </button>
                        )}
                      </div>

                      <div style={{ display: "flex", gap: "0.22rem" }}>
                        <button
                          type="button"
                          className="discover-icon-btn"
                          onClick={() => handleItemFeedback(item, "snoozed")}
                          title="Posponer 30 días"
                        >
                          <Clock size={12} />
                        </button>
                        <button
                          type="button"
                          className="discover-icon-btn"
                          onClick={() => handleItemFeedback(item, "dismissed")}
                          title="Ocultar lanzamiento"
                        >
                          <EyeOff size={12} />
                        </button>
                      </div>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>

          {/* Barra Lateral Derecha "Coming Soon" (exactamente como en Last.fm New Releases) */}
          {showComingSoonSidebar && (
            <aside className="nr-coming-soon-sidebar">
              <div className="nr-cs-header">
                <div style={{ display: "flex", alignItems: "center", gap: "0.42rem" }}>
                  <Sparkles size={15} className="text-amber-400" />
                  <h4>Coming Soon</h4>
                </div>
                <span className="discover-kpi-pill">{comingSoonCount}</span>
              </div>

              <div className="nr-cs-list">
                {data.coming_soon_preview.map((up) => {
                  const upCard = newReleaseToCardItem(up);
                  const upCover =
                    resolvedMediaMap[up.entity_key]?.coverUrl || up.cover_url || "";
                  const isUpWish =
                    wishlistedKeys.has(up.entity_key) || up.wishlist_status === "wishlist";

                  return (
                    <div key={up.entity_key} className="nr-cs-item">
                      <div
                        className="nr-cs-thumb"
                        onClick={() => onOpenDrawer(upCard)}
                        title="Ver detalles del próximo lanzamiento"
                      >
                        {upCover ? (
                          <img src={upCover} alt={up.album} loading="lazy" />
                        ) : (
                          <Disc3 size={20} className="text-slate-500" />
                        )}
                      </div>

                      <div className="nr-cs-info" onClick={() => onOpenDrawer(upCard)}>
                        <div className="nr-cs-title" title={up.album}>
                          {up.album}
                        </div>
                        <div className="nr-cs-artist" title={up.artist}>
                          {up.artist}
                        </div>
                        <div className="nr-cs-date">
                          {formatReleaseDateHuman(up.release_date)}
                        </div>
                      </div>

                      <button
                        type="button"
                        className={`discover-icon-btn ${isUpWish ? "is-wishlisted" : ""}`}
                        onClick={() =>
                          handleItemFeedback(up, isUpWish ? "clear" : "wishlist")
                        }
                        title={
                          isUpWish
                            ? "En tu Wishlist"
                            : "Guardar próximo lanzamiento en Wishlist"
                        }
                      >
                        {isUpWish ? <Check size={12} /> : <BookmarkPlus size={12} />}
                      </button>
                    </div>
                  );
                })}
              </div>

              <button
                type="button"
                className="nr-cs-view-all-btn"
                onClick={() => setReleaseTab("coming_soon")}
              >
                <span>Ver todos los próximos ({comingSoonCount})</span>
                <ChevronRight size={14} />
              </button>
            </aside>
          )}
        </div>
      )}
    </div>
  );
};
