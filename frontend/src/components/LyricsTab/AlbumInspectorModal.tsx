import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  BookOpen,
  Brain,
  ChevronLeft,
  ChevronRight,
  Disc,
  Edit3,
  FileText,
  Layers,
  ListRestart,
  Loader2,
  MessageSquare,
  Play,
  Quote,
  Search,
  Sparkles,
  Volume2,
  X,
} from "lucide-react";
import { apiClient } from "../../api/client";
import {
  AlbumLinkedTrackItem,
  LyricAlbumProfileItem,
  LyricsLLMStatusResponse,
  TrackLyricsDetailResponse,
} from "../../types";
import { formatLyricsSourceLabel, stripLrcTimestamps } from "../../utils/lyrics";
import { MACRO_GENRE_COLOR_BY_ID } from "../../utils/macroGenres";
import { ManualLyricsEditor } from "../common/ManualLyricsEditor";
import { PlexStarRating } from "../common/PlexStarRating";
import { TrackArtwork } from "../common/TrackArtwork";
import { TrackAudioPlayer } from "../VisualizerTab/TrackAudioPlayer";
import {
  BackdropArt,
  ValenceMeter,
  getMacroThemeCssVars,
  hexToRgba,
  resolveMacroThemeColor,
} from "./macroThemeVisuals";
import "./AlbumInspectorModal.css";

interface AlbumInspectorModalProps {
  album: LyricAlbumProfileItem;
  isLlmReady: boolean;
  llmBackendChoice: "auto" | "ollama";
  selectedModelOverride?: string;
  llmStatus?: LyricsLLMStatusResponse | null;
  onClose: () => void;
  onAlbumUpdated: (updated: LyricAlbumProfileItem) => void;
  onLyricsLlmUpdated?: (status: LyricsLLMStatusResponse) => void;
  onTrackRated: (trackId: number, newRating: number) => void;
  onAskChatbotAboutAlbum: (prompt: string) => void;
  onFeedback?: (message: string) => void;
}

function formatDurationShort(sec?: number): string {
  if (!sec || !Number.isFinite(sec) || sec <= 0) return "";
  const total = Math.round(sec);
  const mins = Math.floor(total / 60);
  const rem = total % 60;
  return `${mins}:${rem < 10 ? "0" : ""}${rem}`;
}

function formatNarrativeTypeBadge(
  narrativeType?: string,
  cohesionScore?: number | null
): { label: string; kind: "story" | "thematic" | "collection" } {
  const nt = (narrativeType || "").trim().toLowerCase();
  if (nt === "story_concept") {
    return { label: "Historia Conceptual", kind: "story" };
  }
  if (nt === "collection") {
    return { label: "Colección de Canciones", kind: "collection" };
  }
  if (nt === "thematic_cycle") {
    return { label: "Ciclo Temático", kind: "thematic" };
  }
  if ((cohesionScore ?? 0) >= 0.85) {
    return { label: "Álbum Conceptual", kind: "story" };
  }
  return { label: "Ciclo Temático", kind: "thematic" };
}

function renderGenreBadge(
  macroGenreId?: number,
  macroGenre?: string,
  cleanSubgenres?: string[],
  rawGenre?: string
): React.ReactNode {
  const mgId = macroGenreId ?? 0;
  const mgName = (macroGenre || "").trim();
  const subs = (cleanSubgenres || []).filter((s) => Boolean(s && s.trim()));
  if (mgId > 0 && mgName) {
    const color = MACRO_GENRE_COLOR_BY_ID[mgId] || "#a855f7";
    const subText = subs.length > 0 ? ` · ${subs[0]}` : "";
    return (
      <span
        className="ltr-badge genre"
        style={{
          border: `1px solid ${hexToRgba(color, 0.45)}`,
          background: hexToRgba(color, 0.14),
          color: "#e2e8f0",
          display: "inline-flex",
          alignItems: "center",
          gap: "0.28rem",
          maxWidth: "240px",
        }}
        title={
          subs.length > 0
            ? `Macro-género: ${mgName}\nSubgéneros: ${subs.join(" · ")}`
            : `Macro-género: ${mgName}`
        }
      >
        <span className="mts-dot-sm" style={{ backgroundColor: color }} />
        <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
          {mgName}
          {subText}
        </span>
      </span>
    );
  }
  if (rawGenre?.trim()) {
    return (
      <span className="ltr-badge genre" title={`Género: ${rawGenre}`}>
        {rawGenre}
      </span>
    );
  }
  return null;
}

export const AlbumInspectorModal: React.FC<AlbumInspectorModalProps> = ({
  album,
  isLlmReady,
  llmBackendChoice,
  selectedModelOverride,
  llmStatus,
  onClose,
  onAlbumUpdated,
  onLyricsLlmUpdated,
  onTrackRated,
  onAskChatbotAboutAlbum,
  onFeedback,
}) => {
  const tracks = album.tracks || [];
  const firstTrackId = tracks[0]?.track_id ?? 0;

  // Pista cargada actualmente en el reproductor superior persistente
  const [playerTrackId, setPlayerTrackId] = useState<number>(firstTrackId);
  const [playerAutoPlayNonce, setPlayerAutoPlayNonce] = useState<number | null>(null);
  const [isPlayerPlaying, setIsPlayerPlaying] = useState<boolean>(false);

  // Vista interna: null => vista integral del álbum; objeto => letra completa de una canción
  const [activeTrackIndex, setActiveTrackIndex] = useState<number | null>(null);
  const [trackDetail, setTrackDetail] = useState<TrackLyricsDetailResponse | null>(null);
  const [loadingTrackDetail, setLoadingTrackDetail] = useState<boolean>(false);
  const [editingManualLyrics, setEditingManualLyrics] = useState<boolean>(false);

  // Estado de análisis IA bajo demanda (álbum o pista)
  const [analyzingAlbum, setAnalyzingAlbum] = useState<boolean>(false);
  const [reprocessTracksFirst, setReprocessTracksFirst] = useState<boolean>(false);
  const [modalError, setModalError] = useState<string>("");

  const bodyScrollRef = useRef<HTMLDivElement | null>(null);
  const savedAlbumScrollTopRef = useRef<number>(0);

  // Sincronizar pista inicial del reproductor si cambia el álbum abierto
  useEffect(() => {
    setPlayerTrackId(album.tracks[0]?.track_id ?? 0);
    setPlayerAutoPlayNonce(null);
    setActiveTrackIndex(null);
    setTrackDetail(null);
    setEditingManualLyrics(false);
    setReprocessTracksFirst(false);
    setModalError("");
  }, [album.id]);

  // Cerrar con Escape
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (editingManualLyrics) {
          setEditingManualLyrics(false);
        } else if (activeTrackIndex !== null) {
          setActiveTrackIndex(null);
        } else {
          onClose();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeTrackIndex, editingManualLyrics, onClose]);

  const activeTrack: AlbumLinkedTrackItem | null =
    activeTrackIndex !== null && tracks[activeTrackIndex] ? tracks[activeTrackIndex] : null;

  const playerTrackIndex = useMemo(
    () => tracks.findIndex((t) => t.track_id === playerTrackId),
    [tracks, playerTrackId]
  );
  const playerTrack: AlbumLinkedTrackItem | null =
    playerTrackIndex >= 0 ? tracks[playerTrackIndex] : tracks[0] ?? null;

  // Cargar letra completa al abrir una canción dentro del álbum
  useEffect(() => {
    if (!activeTrack) {
      setTrackDetail(null);
      setEditingManualLyrics(false);
      return;
    }
    let cancelled = false;
    setLoadingTrackDetail(true);
    setModalError("");
    apiClient
      .getTrackLyrics(activeTrack.track_id)
      .then((res) => {
        if (!cancelled) setTrackDetail(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setModalError(
            err instanceof Error ? err.message : "No se pudo cargar la letra de esta pista."
          );
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingTrackDetail(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeTrack?.track_id]);

  // Restaurar posición de scroll al volver de una canción al resumen del álbum
  useEffect(() => {
    if (activeTrackIndex === null && bodyScrollRef.current) {
      bodyScrollRef.current.scrollTop = savedAlbumScrollTopRef.current;
    } else if (activeTrackIndex !== null && bodyScrollRef.current) {
      bodyScrollRef.current.scrollTop = 0;
    }
  }, [activeTrackIndex]);

  const handleOpenTrackLyrics = useCallback((idx: number) => {
    if (bodyScrollRef.current && activeTrackIndex === null) {
      savedAlbumScrollTopRef.current = bodyScrollRef.current.scrollTop;
    }
    setEditingManualLyrics(false);
    setActiveTrackIndex(idx);
  }, [activeTrackIndex]);

  const handlePlayTrackInModal = useCallback((trackId: number, e?: React.MouseEvent) => {
    e?.stopPropagation();
    setPlayerTrackId(trackId);
    setPlayerAutoPlayNonce(Date.now());
  }, []);

  const handlePlayerTrackEnded = useCallback(() => {
    if (playerTrackIndex >= 0 && playerTrackIndex + 1 < tracks.length) {
      const next = tracks[playerTrackIndex + 1];
      setPlayerTrackId(next.track_id);
      setPlayerAutoPlayNonce(Date.now());
    }
  }, [playerTrackIndex, tracks]);

  const handleReanalyzeAlbum = async () => {
    if (analyzingAlbum || !isLlmReady) return;
    setAnalyzingAlbum(true);
    setModalError("");
    try {
      if (reprocessTracksFirst && tracks.length > 0) {
        const res = await apiClient.reprocessAlbumTracksLyrics(
          album.id,
          llmBackendChoice,
          selectedModelOverride,
          true
        );
        onLyricsLlmUpdated?.(res.llm_status);
        const skippedText =
          res.skipped_no_lyrics > 0
            ? ` (${res.skipped_no_lyrics} sin letra omitida${res.skipped_no_lyrics === 1 ? "" : "s"})`
            : "";
        if (res.appended_to_running) {
          onFeedback?.(
            res.queued_count > 0
              ? `Añadidas +${res.queued_count} canciones de «${album.album_name}» a la cola secuencial; al terminar se re-analizará la historia del álbum${skippedText}.`
              : `Las canciones de «${album.album_name}» ya estaban en cola; se re-analizará la historia del álbum al finalizar.`
          );
        } else {
          onFeedback?.(
            `Re-procesando ${res.queued_count} canciones de «${album.album_name}» en cola${skippedText}; al acabar se re-analizará la historia del álbum.`
          );
        }
        return;
      }

      const updated = await apiClient.analyzeSingleAlbumLyrics(
        album.id,
        llmBackendChoice,
        selectedModelOverride
      );
      onAlbumUpdated(updated);
      onFeedback?.(
        `Álbum «${updated.album_name}» re-analizado con historia extendida y capítulos por pista.`
      );
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Error al analizar la narrativa del álbum con IA.";
      setModalError(msg);
    } finally {
      setAnalyzingAlbum(false);
    }
  };

  const handleLocalTrackRated = (trackId: number, newRating: number) => {
    onTrackRated(trackId, newRating);
    const nextTracks = tracks.map((t) =>
      t.track_id === trackId ? { ...t, user_rating: newRating } : t
    );
    const rated = nextTracks.filter((t) => (t.user_rating ?? 0) > 0);
    const nextAvg =
      rated.length > 0
        ? Math.round(
            (rated.reduce((acc, t) => acc + Number(t.user_rating || 0), 0) / rated.length) * 100
          ) / 100
        : null;
    onAlbumUpdated({
      ...album,
      tracks: nextTracks,
      avg_rating: nextAvg,
      rated_tracks_count: rated.length,
    });
  };

  const albumThemeColor = resolveMacroThemeColor(album.macro_theme_color, album.macro_theme_id);
  const activeTrackThemeColor = activeTrack
    ? resolveMacroThemeColor(
        trackDetail?.macro_theme_color ?? activeTrack.macro_theme_color ?? album.macro_theme_color,
        trackDetail?.macro_theme_id ?? activeTrack.macro_theme_id ?? album.macro_theme_id
      )
    : albumThemeColor;
  const effectiveThemeColor = activeTrack ? activeTrackThemeColor : albumThemeColor;
  const modalThemeVars = getMacroThemeCssVars(effectiveThemeColor);

  const narrativeBadge = formatNarrativeTypeBadge(album.narrative_type, album.cohesion_score);
  const fullStoryParagraphs = useMemo(() => {
    const raw = (album.full_story || "").trim();
    if (!raw) return [];
    return raw
      .split(/\n{2,}|\r\n\r\n/)
      .map((p) => p.trim())
      .filter(Boolean);
  }, [album.full_story]);

  const storyActs = album.story_acts || [];
  const hasExtendedNarrative = fullStoryParagraphs.length > 0 || storyActs.length > 0;

  return (
    <div className="lyrics-modal-backdrop" onClick={onClose}>
      <div
        className={`lyrics-modal-card album-inspector-modal-card ${
          effectiveThemeColor ? "has-macro-theme" : ""
        }`}
        style={modalThemeVars}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mts-bg-layer">
          <BackdropArt
            trackId={activeTrack?.track_id ?? playerTrack?.track_id ?? firstTrackId}
            size="md"
            className="lyrics-modal-bg-art"
          />
          <div className="mts-bg-scrim lyrics-modal-bg-scrim" />
        </div>
        {effectiveThemeColor && <div className="lyrics-modal-accent-bar" />}

        {/* CABECERA */}
        <div className="lyrics-modal-head album-inspector-head">
          {activeTrack === null ? (
            <div className="lyrics-modal-head-main">
              <TrackArtwork
                trackId={firstTrackId || null}
                size="md"
                pixelSize={72}
                clickablePreview={true}
                fallbackIcon="disc"
                alt={`${album.artist_name} — ${album.album_name}`}
                caption={`${album.artist_name} — ${album.album_name}`}
              />
              <div className="album-inspector-title-col">
                <div className="album-inspector-kicker-row">
                  <span className={`album-narrative-kind-pill is-${narrativeBadge.kind}`}>
                    <BookOpen size={11} />
                    {narrativeBadge.label}
                  </span>
                  {album.year && <span className="ltr-badge">{album.year}</span>}
                  {renderGenreBadge(
                    album.macro_genre_id,
                    album.macro_genre,
                    album.clean_subgenres,
                    album.genre
                  )}
                  <span className="ltr-badge">{album.track_count} pistas</span>
                  {album.cohesion_score != null && (
                    <span className="ltr-badge" title="Cohesión conceptual del álbum">
                      Cohesión {Math.round(album.cohesion_score * 100)}%
                    </span>
                  )}
                  {(album.total_scrobbles ?? 0) > 0 && (
                    <span
                      className="ltr-badge"
                      title={`Reproducidas ${album.played_tracks_count ?? 0} de ${album.track_count} pistas (${Math.round(
                        album.listen_coverage_pct ?? 0
                      )}%)`}
                    >
                      {album.total_scrobbles} scrobbles
                      {album.listen_coverage_pct
                        ? ` (${Math.round(album.listen_coverage_pct)}%)`
                        : ""}
                    </span>
                  )}
                  {album.avg_rating != null && album.avg_rating > 0 && (
                    <span
                      className="ltr-badge plex-stars"
                      title={`Media en Plex sobre ${album.rated_tracks_count ?? 0}/${album.track_count} pistas valoradas`}
                    >
                      ★ {album.avg_rating.toFixed(1)} ({album.rated_tracks_count ?? 0}/
                      {album.track_count})
                    </span>
                  )}
                </div>

                <h3>
                  {album.album_name}{" "}
                  <span className="album-inspector-artist">— {album.artist_name}</span>
                </h3>

                <div className="lyrics-modal-meta-row">
                  {album.macro_theme_name && (
                    <span
                      className="ltr-macro-badge"
                      style={
                        !albumThemeColor
                          ? { borderColor: "#38bdf8", color: "#38bdf8" }
                          : undefined
                      }
                    >
                      <span
                        className="mts-dot-sm"
                        style={{ backgroundColor: albumThemeColor || "#38bdf8" }}
                      />
                      {album.macro_theme_name}
                      {album.secondary_macro_theme_name
                        ? ` + ${album.secondary_macro_theme_name}`
                        : ""}
                    </span>
                  )}
                  {album.dominant_tone && (
                    <span className="ltr-tone">{album.dominant_tone}</span>
                  )}
                </div>
              </div>
            </div>
          ) : (
            <div className="lyrics-modal-head-main album-track-subview-head">
              <TrackArtwork
                trackId={activeTrack.track_id}
                size="md"
                pixelSize={64}
                clickablePreview={true}
                alt={`${activeTrack.artist || album.artist_name} — ${activeTrack.title}`}
                caption={`${activeTrack.artist || album.artist_name} — ${activeTrack.title}`}
              />
              <div className="album-inspector-title-col">
                <div className="album-subview-nav-row">
                  <button
                    type="button"
                    className="album-back-btn"
                    onClick={() => {
                      setEditingManualLyrics(false);
                      setActiveTrackIndex(null);
                    }}
                  >
                    <ArrowLeft size={13} />
                    <span>Volver a «{album.album_name}»</span>
                  </button>
                  <div className="album-subview-step-btns">
                    <button
                      type="button"
                      className="btn-secondary-xs"
                      disabled={activeTrackIndex === null || activeTrackIndex <= 0}
                      onClick={() => {
                        if (activeTrackIndex !== null && activeTrackIndex > 0) {
                          setEditingManualLyrics(false);
                          setActiveTrackIndex(activeTrackIndex - 1);
                        }
                      }}
                      title="Canción anterior del álbum"
                    >
                      <ChevronLeft size={13} /> Anterior
                    </button>
                    <span className="album-subview-pos">
                      Pista {activeTrack.track_order || (activeTrackIndex ?? 0) + 1} /{" "}
                      {tracks.length}
                    </span>
                    <button
                      type="button"
                      className="btn-secondary-xs"
                      disabled={
                        activeTrackIndex === null || activeTrackIndex >= tracks.length - 1
                      }
                      onClick={() => {
                        if (activeTrackIndex !== null && activeTrackIndex < tracks.length - 1) {
                          setEditingManualLyrics(false);
                          setActiveTrackIndex(activeTrackIndex + 1);
                        }
                      }}
                      title="Siguiente canción del álbum"
                    >
                      Siguiente <ChevronRight size={13} />
                    </button>
                  </div>
                </div>

                <h3>
                  {activeTrack.track_order}. {activeTrack.title}{" "}
                  <span className="album-inspector-artist">
                    — {activeTrack.artist || album.artist_name}
                  </span>
                </h3>

                <div className="lyrics-modal-meta-row">
                  <span className="ltr-badge">
                    {formatLyricsSourceLabel(
                      trackDetail?.source || activeTrack.lyrics_source || ""
                    )}
                  </span>
                  <span className="ltr-badge">
                    {(trackDetail?.language || activeTrack.language || "N/A").toUpperCase()}
                  </span>
                  {(trackDetail?.is_synced ?? activeTrack.is_synced) && (
                    <span className="ltr-badge lrc">.LRC</span>
                  )}
                  {(trackDetail?.macro_theme_name || activeTrack.macro_theme_name) && (
                    <span
                      className="ltr-macro-badge"
                      style={
                        !activeTrackThemeColor
                          ? { borderColor: "#38bdf8", color: "#38bdf8" }
                          : undefined
                      }
                    >
                      <span
                        className="mts-dot-sm"
                        style={{ backgroundColor: activeTrackThemeColor || "#38bdf8" }}
                      />
                      {trackDetail?.macro_theme_name || activeTrack.macro_theme_name}
                    </span>
                  )}
                  <PlexStarRating
                    trackId={activeTrack.track_id}
                    rating={activeTrack.user_rating ?? 0}
                    size="sm"
                    showSyncHint={true}
                    onRated={(tid, nextR) => handleLocalTrackRated(tid, nextR)}
                  />
                  {playerTrackId !== activeTrack.track_id && (
                    <button
                      type="button"
                      className="btn-secondary-xs"
                      onClick={() => handlePlayTrackInModal(activeTrack.track_id)}
                      title="Reproducir esta pista ahora"
                    >
                      <Play size={12} /> Escuchar esta pista
                    </button>
                  )}
                </div>
              </div>
            </div>
          )}

          <button
            type="button"
            className="lyrics-modal-close-btn"
            onClick={onClose}
            aria-label="Cerrar"
          >
            <X size={18} />
          </button>
        </div>

        {/* REPRODUCTOR PERSISTENTE DEL ÁLBUM */}
        {playerTrack && (
          <div className="album-persistent-player-wrap">
            <div className="album-persistent-player-bar">
              <div className="album-player-now-info">
                <Volume2 size={13} className={isPlayerPlaying ? "is-pulsing" : ""} />
                <span className="album-player-now-label">
                  Pista {playerTrack.track_order || playerTrackIndex + 1}/{tracks.length}:
                </span>
                <strong className="album-player-now-title">{playerTrack.title}</strong>
              </div>
              <div className="album-player-skip-btns">
                <button
                  type="button"
                  className="btn-secondary-xs"
                  disabled={playerTrackIndex <= 0}
                  onClick={() => {
                    if (playerTrackIndex > 0) {
                      handlePlayTrackInModal(tracks[playerTrackIndex - 1].track_id);
                    }
                  }}
                  title="Pista anterior"
                >
                  <ChevronLeft size={13} />
                </button>
                <button
                  type="button"
                  className="btn-secondary-xs"
                  disabled={playerTrackIndex < 0 || playerTrackIndex >= tracks.length - 1}
                  onClick={() => {
                    if (playerTrackIndex >= 0 && playerTrackIndex + 1 < tracks.length) {
                      handlePlayTrackInModal(tracks[playerTrackIndex + 1].track_id);
                    }
                  }}
                  title="Siguiente pista"
                >
                  <ChevronRight size={13} />
                </button>
              </div>
            </div>
            <TrackAudioPlayer
              trackId={playerTrack.track_id}
              isDemo={false}
              title={playerTrack.title}
              artist={album.artist_name}
              album={album.album_name}
              fallbackDurationSec={playerTrack.duration_sec ?? 0}
              autoPlayNonce={playerAutoPlayNonce}
              onTrackEnded={handlePlayerTrackEnded}
              onPlayingChange={setIsPlayerPlaying}
            />
          </div>
        )}

        {/* CUERPO SCROLLABLE */}
        <div ref={bodyScrollRef} className="lyrics-modal-body album-inspector-body">
          {modalError && (
            <div className="lyrics-feedback-banner">
              <span>{modalError}</span>
              <button type="button" onClick={() => setModalError("")}>
                <X size={14} />
              </button>
            </div>
          )}

          {analyzingAlbum && (
            <div className="album-analyzing-banner">
              <Loader2 size={16} className="spin" />
              <span>
                Analizando las {tracks.length} canciones de «{album.album_name}» en orden para
                construir la crónica completa, actos y capítulos por pista...
              </span>
            </div>
          )}

          {activeTrack === null ? (
            <>
              {/* 1. CONCEPTO GLOBAL, PROGRESIÓN EMOCIONAL Y SÍMBOLOS */}
              <section className="inspector-theme-card lyrics-modal-theme-card album-concept-section">
                <div className="album-section-head">
                  <h4>
                    <Disc size={14} /> Tesis Conceptual y Universo del Disco
                  </h4>
                  {album.album_valence != null && (
                    <ValenceMeter value={album.album_valence} />
                  )}
                </div>

                {album.concept_summary && (
                  <p className="album-concept-lead">{album.concept_summary}</p>
                )}

                {album.emotional_progression && (
                  <div className="album-progression-box">
                    <strong>Progresión emocional:</strong> {album.emotional_progression}
                  </div>
                )}

                {(album.sub_topics.length > 0 || album.recurring_motifs.length > 0) && (
                  <div className="album-taxonomies-wrap">
                    {album.sub_topics.length > 0 && (
                      <div className="ltr-tags-row">
                        {album.sub_topics.map((st, idx) => (
                          <span key={`st-${idx}`} className="subtopic-chip">
                            #{st}
                          </span>
                        ))}
                      </div>
                    )}
                    {album.recurring_motifs.length > 0 && (
                      <div className="album-motifs-row">
                        <span className="album-motifs-label">Símbolos y motivos:</span>
                        {album.recurring_motifs.map((mt, idx) => (
                          <span key={`mt-${idx}`} className="ltr-badge album-motif-chip">
                            {mt}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </section>

              {/* 2. ARCO NARRATIVO COMPLETO E HISTORIA POR ACTOS */}
              <section className="album-story-section">
                <div className="album-section-head">
                  <h4>
                    <BookOpen size={14} />{" "}
                    {narrativeBadge.kind === "story"
                      ? "Historia Completa y Arco Narrativo del Álbum"
                      : "Recorrido Lírico y Evolución del Álbum"}
                  </h4>
                  {!hasExtendedNarrative && isLlmReady && (
                    <button
                      type="button"
                      className="btn-secondary-xs album-enrich-inline-btn"
                      disabled={analyzingAlbum}
                      onClick={handleReanalyzeAlbum}
                    >
                      <Sparkles size={12} /> Generar crónica extendida con IA
                    </button>
                  )}
                </div>

                {album.narrative_arc && (
                  <blockquote className="album-arc-epigraph">
                    <strong>Arco general:</strong> {album.narrative_arc}
                  </blockquote>
                )}

                {fullStoryParagraphs.length > 0 ? (
                  <div className="album-full-story-prose">
                    {fullStoryParagraphs.map((para, idx) => (
                      <p key={idx}>{para}</p>
                    ))}
                  </div>
                ) : (
                  !analyzingAlbum && (
                    <div className="album-legacy-story-hint">
                      <span>
                        Este álbum fue procesado con el formato resumido anterior. Pulsa{" "}
                        <strong>«Re-analizar historia con IA»</strong> abajo para desbloquear la
                        crónica narrativa extensa, la división por actos y el relato detallado de
                        cada canción.
                      </span>
                    </div>
                  )
                )}

                {storyActs.length > 0 && (
                  <div className="album-acts-grid">
                    {storyActs.map((act, idx) => (
                      <div key={idx} className="album-act-card">
                        <div className="album-act-head">
                          <strong>{act.act_title || `Acto ${idx + 1}`}</strong>
                          {act.track_range && (
                            <span className="ltr-badge">{act.track_range}</span>
                          )}
                        </div>
                        {act.summary && <p>{act.summary}</p>}
                      </div>
                    ))}
                  </div>
                )}
              </section>

              {/* 3. HISTORIA DE CADA CANCIÓN Y TRACKLIST INTERACTIVO */}
              <section className="album-tracklist-section">
                <div className="album-section-head">
                  <h4>
                    <Layers size={14} /> Historia Canción a Canción y Lista de Pistas (
                    {tracks.length})
                  </h4>
                  <span className="album-tracklist-hint">
                    Pulsa Play para escuchar o haz clic en una pista para abrir su letra
                  </span>
                </div>

                <div className="album-story-tracklist">
                  {tracks.map((tr, idx) => {
                    const trColor = resolveMacroThemeColor(
                      tr.macro_theme_color,
                      tr.macro_theme_id
                    );
                    const isLoadedInPlayer = playerTrack?.track_id === tr.track_id;
                    const durTxt = formatDurationShort(tr.duration_sec);

                    return (
                      <div
                        key={tr.track_id}
                        role="button"
                        tabIndex={0}
                        className={`album-story-track-card ${
                          isLoadedInPlayer ? "is-player-active" : ""
                        }`}
                        style={
                          trColor
                            ? { borderLeft: `3px solid ${hexToRgba(trColor, 0.8)}` }
                            : undefined
                        }
                        onClick={() => {
                          if (window.getSelection()?.toString()) return;
                          handleOpenTrackLyrics(idx);
                        }}
                        onKeyDown={(e) => {
                          if (e.target !== e.currentTarget) return;
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            handleOpenTrackLyrics(idx);
                          }
                        }}
                      >
                        <div className="album-story-track-top">
                          <div className="album-story-track-left">
                            <button
                              type="button"
                              className={`album-track-play-btn ${
                                isLoadedInPlayer && isPlayerPlaying ? "is-playing" : ""
                              }`}
                              onClick={(e) => handlePlayTrackInModal(tr.track_id, e)}
                              title={`Reproducir ${tr.title}`}
                            >
                              <Play size={12} />
                            </button>
                            <span className="album-track-order-num">
                              {tr.track_order || idx + 1}.
                            </span>
                            <strong className="album-track-title">{tr.title}</strong>
                            {durTxt && <span className="album-track-dur">{durTxt}</span>}
                            {tr.macro_theme_name && (
                              <span className="album-track-theme-pill">
                                <span
                                  className="mts-dot-sm"
                                  style={{ backgroundColor: trColor || "#38bdf8" }}
                                />
                                {tr.macro_theme_name}
                              </span>
                            )}
                          </div>

                          <div
                            className="album-story-track-right"
                            onClick={(e) => e.stopPropagation()}
                          >
                            {(tr.user_play_count ?? 0) > 0 && (
                              <span className="album-track-plays">
                                {tr.user_play_count} escuchas
                              </span>
                            )}
                            <PlexStarRating
                              trackId={tr.track_id}
                              rating={tr.user_rating ?? 0}
                              size="sm"
                              onRated={(tid, nextR) => handleLocalTrackRated(tid, nextR)}
                            />
                            <button
                              type="button"
                              className="btn-secondary-xs album-open-lyrics-btn"
                              onClick={() => handleOpenTrackLyrics(idx)}
                              title="Abrir letra completa de esta canción"
                            >
                              <FileText size={12} /> Letra
                            </button>
                          </div>
                        </div>

                        {(tr.role_in_album || tr.track_summary) && (
                          <p className="album-story-track-narrative">
                            {tr.role_in_album || tr.track_summary}
                          </p>
                        )}

                        {tr.key_quote && (
                          <div className="album-story-track-quote">
                            <Quote size={11} />
                            <span>«{tr.key_quote}»</span>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </section>
            </>
          ) : (
            /* SUB-VISTA DE CANCIÓN INDIVIDUAL DENTRO DEL MODAL DEL ÁLBUM */
            <>
              {activeTrack.role_in_album && (
                <div className="inspector-theme-card album-context-card">
                  <div className="theme-metrics-pills">
                    <span className="theme-tone-pill">
                      Capítulo {activeTrack.track_order || (activeTrackIndex ?? 0) + 1} de{" "}
                      {tracks.length} en «{album.album_name}»
                    </span>
                  </div>
                  <p className="theme-summary">{activeTrack.role_in_album}</p>
                </div>
              )}

              {loadingTrackDetail ? (
                <div className="loading-inline">
                  <Loader2 size={15} className="spin" /> Cargando letra completa...
                </div>
              ) : (
                <>
                  {trackDetail &&
                    (trackDetail.summary ||
                      trackDetail.emotional_tone ||
                      trackDetail.sub_topics.length > 0 ||
                      trackDetail.key_quote) && (
                      <div className="inspector-theme-card lyrics-modal-theme-card">
                        {trackDetail.summary && (
                          <p className="theme-summary">{trackDetail.summary}</p>
                        )}
                        {(trackDetail.emotional_tone ||
                          trackDetail.sub_topics.length > 0) && (
                          <div className="ltr-tags-row">
                            {trackDetail.emotional_tone && (
                              <span className="ltr-tone">{trackDetail.emotional_tone}</span>
                            )}
                            {trackDetail.sub_topics.map((st, idx) => (
                              <span key={`${st}-${idx}`} className="subtopic-chip">
                                #{st}
                              </span>
                            ))}
                          </div>
                        )}
                        {trackDetail.key_quote && (
                          <div className="mts-quote lyrics-modal-quote">
                            <Quote size={12} />
                            <span>«{trackDetail.key_quote}»</span>
                          </div>
                        )}
                        {(trackDetail.lyric_valence != null ||
                          trackDetail.poetic_density != null) && (
                          <div className="lyrics-modal-metrics-foot">
                            {trackDetail.lyric_valence != null && (
                              <ValenceMeter value={trackDetail.lyric_valence} />
                            )}
                            {trackDetail.poetic_density != null && (
                              <span className="mts-poetic-mini">
                                Poesía {Math.round(trackDetail.poetic_density * 100)}%
                              </span>
                            )}
                          </div>
                        )}
                      </div>
                    )}

                  {editingManualLyrics ? (
                    <ManualLyricsEditor
                      trackId={activeTrack.track_id}
                      artist={activeTrack.artist || album.artist_name}
                      title={activeTrack.title}
                      initialPlainLyrics={trackDetail?.plain_lyrics}
                      initialSyncedLrc={trackDetail?.synced_lrc}
                      canAnalyzeLlm={isLlmReady}
                      llmBackend={llmBackendChoice}
                      llmModelName={selectedModelOverride}
                      onSaved={(updated, analyzedWithLlm, warningMessage) => {
                        setTrackDetail(updated);
                        setEditingManualLyrics(false);
                        onFeedback?.(
                          warningMessage
                            ? warningMessage
                            : analyzedWithLlm
                              ? "Letra manual guardada y analizada con IA."
                              : "Letra guardada manualmente."
                        );
                      }}
                      onCancel={() => setEditingManualLyrics(false)}
                    />
                  ) : (
                    <>
                      <pre className="modal-lyrics-pre">
                        {stripLrcTimestamps(
                          trackDetail?.plain_lyrics || trackDetail?.synced_lrc || ""
                        ) || "Sin letra capturada para esta pista."}
                      </pre>
                      {!trackDetail?.plain_lyrics && !trackDetail?.synced_lrc && (
                        <div className="manual-empty-cta">
                          <button
                            type="button"
                            className="btn-primary-sm"
                            onClick={() => setEditingManualLyrics(true)}
                          >
                            <Edit3 size={14} /> Buscar en Genius / Pegar letra manualmente
                          </button>
                        </div>
                      )}
                    </>
                  )}
                </>
              )}
            </>
          )}
        </div>

        {/* BARRA DE PROGRESO EN VIVO DE COLA DE RE-PROCESADO */}
        {llmStatus?.is_running && (
          <div className="album-reprocess-queue-bar">
            <div className="album-reprocess-queue-info">
              <Loader2 size={13} className="spin" />
              <span className="album-reprocess-queue-count">
                {llmStatus.phase === "analyzing_album"
                  ? "Historia del álbum"
                  : `Cola IA: ${llmStatus.processed}/${llmStatus.total}`}
              </span>
              {(llmStatus.phase === "clustering" || llmStatus.phase === "analyzing_album"
                ? llmStatus.message
                : llmStatus.current_track || llmStatus.message) && (
                <span
                  className="album-reprocess-queue-track"
                  title={
                    llmStatus.phase === "clustering" || llmStatus.phase === "analyzing_album"
                      ? llmStatus.message
                      : llmStatus.current_track || llmStatus.message
                  }
                >
                  ·{" "}
                  {llmStatus.phase === "clustering" || llmStatus.phase === "analyzing_album"
                    ? llmStatus.message
                    : llmStatus.current_track || llmStatus.message}
                </span>
              )}
            </div>
            <div className="album-reprocess-queue-trackbar">
              <div
                className="album-reprocess-queue-fill"
                style={{
                  width: `${
                    llmStatus.total > 0
                      ? Math.min(100, Math.round((llmStatus.processed / llmStatus.total) * 100))
                      : 0
                  }%`,
                }}
              />
            </div>
          </div>
        )}

        {/* PIE DEL MODAL */}
        <div className="lyrics-modal-foot album-inspector-foot">
          {activeTrack === null ? (
            <>
              <button
                type="button"
                className="btn-secondary"
                disabled={!isLlmReady}
                title={
                  isLlmReady
                    ? "Consultar al Chatbot RAG sobre la historia, símbolos y pistas de este álbum"
                    : "Requiere LM Studio activo"
                }
                onClick={() => {
                  onAskChatbotAboutAlbum(
                    `Analiza en profundidad el álbum "${album.album_name}" de ${album.artist_name}: su historia o arco conceptual, sus símbolos clave y las canciones más importantes del disco.`
                  );
                  onClose();
                }}
              >
                <MessageSquare size={14} /> Preguntar al Chatbot IA
              </button>
              <div className="album-foot-right-btns">
                <button
                  type="button"
                  role="switch"
                  aria-checked={reprocessTracksFirst}
                  className={`album-reprocess-toggle ${reprocessTracksFirst ? "is-active" : ""}`}
                  disabled={!isLlmReady || tracks.length === 0 || analyzingAlbum}
                  title={
                    !isLlmReady
                      ? "Requiere LM Studio activo"
                      : reprocessTracksFirst
                      ? "Activado: al pulsar el botón principal se re-analizarán antes todas las canciones en cola y al final la historia del álbum"
                      : "Desactivado: el botón principal solo re-analiza la historia del álbum"
                  }
                  onClick={() => setReprocessTracksFirst((prev) => !prev)}
                >
                  <span className="album-toggle-switch" aria-hidden="true">
                    <span className="album-toggle-thumb" />
                  </span>
                  <ListRestart size={14} />
                  <span>Re-analizar canciones antes</span>
                </button>
                <button
                  type="button"
                  className="btn-primary-sm purple"
                  disabled={analyzingAlbum || !isLlmReady}
                  title={
                    !isLlmReady
                      ? "Requiere LM Studio activo"
                      : reprocessTracksFirst
                      ? "Re-procesar una detrás de otra todas las canciones del álbum con IA y después re-analizar la historia completa del disco"
                      : "Re-analizar este álbum con el nuevo prompt narrativo extenso (historia completa, actos y capítulos por canción)"
                  }
                  onClick={handleReanalyzeAlbum}
                >
                  {analyzingAlbum ? (
                    <>
                      <Loader2 size={14} className="spin" />{" "}
                      {reprocessTracksFirst ? "Encolando..." : "Analizando álbum..."}
                    </>
                  ) : (
                    <>
                      <Brain size={14} />{" "}
                      {reprocessTracksFirst
                        ? "Re-analizar canciones e historia"
                        : "Re-analizar historia con IA"}
                    </>
                  )}
                </button>
              </div>
            </>
          ) : (
            <>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => {
                  setEditingManualLyrics(false);
                  setActiveTrackIndex(null);
                }}
              >
                <ArrowLeft size={14} /> Volver al álbum
              </button>
              <div className="album-foot-right-btns">
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={loadingTrackDetail}
                  onClick={() => setEditingManualLyrics((v) => !v)}
                >
                  <Edit3 size={14} /> {editingManualLyrics ? "Ver letra" : "Editar / Pegar letra"}
                </button>
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={loadingTrackDetail}
                  onClick={async () => {
                    setLoadingTrackDetail(true);
                    setModalError("");
                    try {
                      const d = await apiClient.captureSingleTrackLyrics(activeTrack.track_id);
                      setTrackDetail(d);
                    } catch (err) {
                      setModalError(
                        err instanceof Error ? err.message : "Error al re-capturar la letra."
                      );
                    } finally {
                      setLoadingTrackDetail(false);
                    }
                  }}
                >
                  <Search size={14} /> Re-capturar letra
                </button>
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={loadingTrackDetail || !isLlmReady}
                  onClick={async () => {
                    setLoadingTrackDetail(true);
                    setModalError("");
                    try {
                      const d = await apiClient.analyzeSingleTrackLyrics(
                        activeTrack.track_id,
                        llmBackendChoice,
                        selectedModelOverride
                      );
                      setTrackDetail(d);
                    } catch (err) {
                      setModalError(
                        err instanceof Error ? err.message : "Error al analizar la pista con IA."
                      );
                    } finally {
                      setLoadingTrackDetail(false);
                    }
                  }}
                >
                  <Brain size={14} /> Analizar pista con IA
                </button>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
