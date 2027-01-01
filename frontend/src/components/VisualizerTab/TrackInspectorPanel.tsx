import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Brain,
  Crosshair,
  Edit3,
  ExternalLink,
  FileText,
  Globe,
  Headphones,
  History,
  MessageSquare,
  Quote,
  Radio,
  Search,
  Star,
  Tag,
  TrendingUp,
  X,
} from "lucide-react";
import { apiClient } from "../../api/client";
import {
  TrackDetailResponse,
  TrackLyricsDetailResponse,
  TrackSimilarityResponse,
  TrackSummaryNode,
} from "../../types";
import { formatLyricsSourceLabel, stripLrcTimestamps } from "../../utils/lyrics";
import { ManualLyricsEditor } from "../common/ManualLyricsEditor";
import { PlexStarRating } from "../common/PlexStarRating";
import { TrackArtwork } from "../common/TrackArtwork";
import { BackdropArt, getMacroThemeCssVars, resolveMacroThemeColor } from "../LyricsTab/macroThemeVisuals";
import { MACRO_GENRE_COLOR_BY_ID } from "../../utils/macroGenres";
import { TrackAudioPlayer } from "./TrackAudioPlayer";

interface TrackInspectorPanelProps {
  selectedSummary: TrackSummaryNode | null;
  trackDetail: TrackDetailResponse | null;
  loadingDetail: boolean;
  similarityData: TrackSimilarityResponse | null;
  loadingSimilarity: boolean;
  isDemo?: boolean;
  allNodes?: TrackSummaryNode[];
  onSelectTrack?: (node: TrackSummaryNode) => void;
  onClose: () => void;
  onLocateTrack: (trackId: number) => void;
  onTrackRated?: (trackId: number, newRating: number) => void;
  onAskChatbotAboutTrack?: (prompt: string) => void;
}

interface ParsedLrcLine {
  timeSec: number;
  timeTag: string;
  text: string;
}

function parseLrcLines(lrcText: string): ParsedLrcLine[] {
  if (!lrcText) return [];
  const rows: ParsedLrcLine[] = [];
  const tagRe = /\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]/g;
  for (const rawLine of lrcText.split(/\r?\n/)) {
    const tags: { sec: number; label: string }[] = [];
    let match: RegExpExecArray | null;
    tagRe.lastIndex = 0;
    while ((match = tagRe.exec(rawLine)) !== null) {
      const mins = parseInt(match[1], 10);
      const secs = parseInt(match[2], 10);
      const fracRaw = match[3] || "0";
      const frac =
        fracRaw.length === 3 ? parseInt(fracRaw, 10) / 1000 : parseInt(fracRaw, 10) / 100;
      tags.push({
        sec: mins * 60 + secs + frac,
        label: `${match[1].padStart(2, "0")}:${match[2]}`,
      });
    }
    const text = rawLine.replace(tagRe, "").trim();
    if (tags.length > 0 && text) {
      for (const t of tags) {
        rows.push({ timeSec: t.sec, timeTag: t.label, text });
      }
    }
  }
  rows.sort((a, b) => a.timeSec - b.timeSec);
  return rows;
}

const PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

export const TrackInspectorPanel: React.FC<TrackInspectorPanelProps> = ({
  selectedSummary,
  trackDetail,
  loadingDetail,
  similarityData,
  loadingSimilarity,
  isDemo = false,
  allNodes = [],
  onSelectTrack,
  onClose,
  onLocateTrack,
  onTrackRated,
  onAskChatbotAboutTrack,
}) => {
  if (!selectedSummary) {
    return null;
  }

  const [enriching, setEnriching] = useState(false);
  const [liveDetail, setLiveDetail] = useState<TrackDetailResponse | null>(null);
  const [playbackTimeSec, setPlaybackTimeSec] = useState<number>(0);
  const [seekRequest, setSeekRequest] = useState<{ timeSec: number; nonce: number } | null>(null);
  const [lyricsOverride, setLyricsOverride] = useState<TrackLyricsDetailResponse | null>(null);
  const [capturingLyrics, setCapturingLyrics] = useState(false);
  const [analyzingLyrics, setAnalyzingLyrics] = useState(false);
  const [lyricsMsg, setLyricsMsg] = useState<string>("");
  const [lyricsExpanded, setLyricsExpanded] = useState<boolean>(true);
  const [editingManualLyrics, setEditingManualLyrics] = useState<boolean>(false);
  const lrcScrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setLiveDetail(trackDetail);
    setLyricsOverride(null);
    setLyricsMsg("");
    setEditingManualLyrics(false);
    setPlaybackTimeSec(0);
    setSeekRequest(null);
  }, [trackDetail, selectedSummary.id]);

  const detail = liveDetail || trackDetail;
  const lyricsData = lyricsOverride || detail?.lyrics_data || null;
  const lyricsMacroColor = resolveMacroThemeColor(
    lyricsData?.macro_theme_color,
    lyricsData?.macro_theme_id
  );
  const albumMacroColor =
    resolveMacroThemeColor(
      lyricsData?.album_profile?.macro_theme_color,
      lyricsData?.album_profile?.macro_theme_id
    ) || lyricsMacroColor;
  const lyricsThemeVars = getMacroThemeCssVars(lyricsMacroColor);
  const albumThemeVars = getMacroThemeCssVars(albumMacroColor);

  const parsedLrc = useMemo(() => {
    if (!lyricsData?.is_synced || !lyricsData.synced_lrc) return [];
    return parseLrcLines(lyricsData.synced_lrc);
  }, [lyricsData?.is_synced, lyricsData?.synced_lrc]);

  const activeLrcIndex = useMemo(() => {
    if (parsedLrc.length === 0) return -1;
    let active = -1;
    for (let i = 0; i < parsedLrc.length; i++) {
      if (parsedLrc[i].timeSec <= playbackTimeSec + 0.15) {
        active = i;
      } else {
        break;
      }
    }
    return active;
  }, [parsedLrc, playbackTimeSec]);

  useEffect(() => {
    if (activeLrcIndex < 0 || !lrcScrollRef.current) return;
    const container = lrcScrollRef.current;
    const activeEl = container.querySelector(`[data-lrc-idx="${activeLrcIndex}"]`) as HTMLElement | null;
    if (activeEl) {
      const targetTop = activeEl.offsetTop - container.clientHeight * 0.38;
      container.scrollTo({ top: Math.max(0, targetTop), behavior: "smooth" });
    }
  }, [activeLrcIndex]);

  const pitchIdx = Math.round(detail?.scalar_metrics?.key_pitch_class ?? selectedSummary.metrics?.key_pitch_class ?? -1);
  const keyName = pitchIdx >= 0 && pitchIdx < 12 ? PITCH_NAMES[pitchIdx] : null;
  const bpmVal = detail?.scalar_metrics?.bpm ?? selectedSummary.metrics?.bpm ?? null;
  const lufsVal = detail?.scalar_metrics?.lufs_integrated_approx ?? selectedSummary.metrics?.lufs_integrated_approx ?? null;
  const durationVal = detail?.scalar_metrics?.duration_sec ?? selectedSummary.metrics?.duration_sec ?? 0;

  const playCount = detail?.user_play_count ?? selectedSummary.user_play_count ?? 0;
  const userRating = detail?.user_rating ?? selectedSummary.user_rating ?? 0;
  const plexViewCount = detail?.plex_view_count ?? 0;
  const lastPlayedAt = detail?.last_played_at ?? selectedSummary.last_played_at ?? null;
  const fileAddedAt = detail?.file_added_at ?? selectedSummary.file_added_at ?? null;
  const recentScrobbles = detail?.recent_scrobbles || [];

  const nodesById = useMemo(() => {
    const map = new Map<number, TrackSummaryNode>();
    for (let i = 0; i < allNodes.length; i++) {
      map.set(allNodes[i].id, allNodes[i]);
    }
    return map;
  }, [allNodes]);

  const handleAskChatbot = () => {
    if (!onAskChatbotAboutTrack || isDemo) return;
    const albumPart = selectedSummary.album ? ` (del álbum "${selectedSummary.album}")` : "";
    onAskChatbotAboutTrack(
      `Analiza en profundidad "${selectedSummary.title}" de ${selectedSummary.artist}${albumPart}: temática, papel en el disco y qué otras canciones de la biblioteca conectan con ella.`
    );
  };

  const formatPlexStars = (rating: number) => {
    const clamped = Math.max(0, Math.min(5, rating));
    const full = Math.floor(clamped);
    const hasHalf = clamped - full >= 0.4;
    return `${"★".repeat(full)}${hasHalf ? "½" : ""} ${clamped.toFixed(1)}`;
  };

  const formatScrobbleDate = (iso?: string | null) => {
    if (!iso) return "Sin registros";
    try {
      return new Date(iso).toLocaleString("es-ES", {
        day: "2-digit",
        month: "short",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return iso;
    }
  };

  const handleCaptureLyrics = async () => {
    if (!selectedSummary || isDemo) return;
    try {
      setCapturingLyrics(true);
      setLyricsMsg("");
      const updated = await apiClient.captureSingleTrackLyrics(selectedSummary.id);
      setLyricsOverride(updated);
      if (updated.lyrics_status === "not_found") {
        setLyricsMsg(
          "No se encontró en metadata local, LRCLIB ni Lyrics.ovh. Usa «Editar / Pegar» para buscarla en Genius."
        );
      } else if (updated.lyrics_status === "instrumental") {
        setLyricsMsg("Marcada como pista instrumental.");
      }
    } catch (err) {
      setLyricsMsg(err instanceof Error ? err.message : "Error al buscar letra.");
    } finally {
      setCapturingLyrics(false);
    }
  };

  const handleAnalyzeLyrics = async () => {
    if (!selectedSummary || isDemo) return;
    try {
      setAnalyzingLyrics(true);
      setLyricsMsg("");
      const updated = await apiClient.analyzeSingleTrackLyrics(selectedSummary.id, "auto");
      setLyricsOverride(updated);
    } catch (err) {
      setLyricsMsg(err instanceof Error ? err.message : "Error al analizar temática.");
    } finally {
      setAnalyzingLyrics(false);
    }
  };

  const handleEnrichOnline = async () => {
    if (!selectedSummary || isDemo) return;
    try {
      setEnriching(true);
      const updated = await apiClient.enrichSingleTrack(selectedSummary.id, false, false);
      setLiveDetail(updated);
    } catch (err) {
      console.error("Error al enriquecer pista individual:", err);
    } finally {
      setEnriching(false);
    }
  };

  return (
    <aside className="inspector-panel">
      <div className="inspector-header">
        <div className="vts-bg-layer">
          {!isDemo && (
            <BackdropArt trackId={selectedSummary.id} size="md" className="vts-bg-art" />
          )}
          <div className="vts-bg-scrim vts-inspector-scrim" />
        </div>
        <div className="vts-accent-bar" />
        <div className="inspector-header-main">
          <TrackArtwork
            trackId={selectedSummary.id}
            size="md"
            pixelSize={76}
            isDemo={isDemo}
            clickablePreview={true}
            alt={`${selectedSummary.artist} — ${selectedSummary.album || selectedSummary.title}`}
            caption={`${selectedSummary.artist} — ${selectedSummary.album || selectedSummary.title}`}
          />
          <div className="inspector-title-group">
            <div className="inspector-badges">
            <span className="badge-fmt">{selectedSummary.format}</span>
            {bpmVal != null && bpmVal > 0 && (
              <span className="badge-tech">{Math.round(bpmVal)} BPM</span>
            )}
            {keyName && <span className="badge-tech">{keyName}</span>}
            {lufsVal != null && Number.isFinite(lufsVal) && (
              <span className="badge-tech">{lufsVal.toFixed(1)} LUFS</span>
            )}
            {selectedSummary.year ? (
              <span className="badge-tech">{selectedSummary.year}</span>
            ) : null}
            {playCount > 0 ? (
              <span className="badge-plays-lastfm" title="Reproducciones totales en Last.fm">
                <Headphones size={11} /> {playCount.toLocaleString("es-ES")}
              </span>
            ) : !isDemo ? (
              <span className="badge-tech" title="0 escuchas registradas en Last.fm">
                💎 Joya olvidada
              </span>
            ) : null}
          </div>
          <h3>{selectedSummary.title}</h3>
          <p className="inspector-artist">
            {selectedSummary.artist}
            {selectedSummary.album ? (
              <>
                {" "}— <em>{selectedSummary.album}</em>
              </>
            ) : null}
          </p>
          {!isDemo && (
            <div className="inspector-header-rating">
              <span className="inspector-header-rating-label">Plex:</span>
              <PlexStarRating
                trackId={selectedSummary.id}
                rating={userRating}
                size="sm"
                onRated={(tid, newRating) => {
                  setLiveDetail((prev) => (prev ? { ...prev, user_rating: newRating } : prev));
                  onTrackRated?.(tid, newRating);
                }}
              />
            </div>
          )}
          </div>
        </div>
        <button type="button" className="icon-close-btn" onClick={onClose} title="Cerrar inspector">
          <X size={18} />
        </button>
      </div>

      <div className="inspector-body">
        {/* Mini-reproductor interactivo con forma de onda + Acciones puente */}
        <section className="inspector-section inspector-player-section">
          <TrackAudioPlayer
            trackId={selectedSummary.id}
            isDemo={isDemo}
            title={selectedSummary.title}
            artist={selectedSummary.artist}
            album={selectedSummary.album}
            fallbackDurationSec={durationVal}
            onTimeUpdateSec={setPlaybackTimeSec}
            externalSeekRequest={seekRequest}
          />
          {!isDemo && onAskChatbotAboutTrack && (
            <div className="inspector-bridge-actions">
              <button
                type="button"
                className="btn-inspector-bridge"
                onClick={handleAskChatbot}
                title="Abrir el Chatbot Musicólogo con una pregunta preparada sobre esta canción"
              >
                <MessageSquare size={13} />
                <span>Preguntar al Chatbot</span>
              </button>
            </div>
          )}
        </section>

        {/* Letra Sincronizada .LRC + Análisis Temático IA */}
        <section className="inspector-section inspector-lyrics-section">
          <div className="section-header-row">
            <h4
              style={{ cursor: "pointer" }}
              onClick={() => setLyricsExpanded((v) => !v)}
              title="Expandir / contraer bloque de letra y temas"
            >
              <FileText size={15} /> Letra, Karaoke .LRC y Temática IA
            </h4>
            {!isDemo && (
              <div className="lyrics-action-pills">
                <button
                  type="button"
                  className="btn-enrich-track"
                  onClick={handleCaptureLyrics}
                  disabled={capturingLyrics || analyzingLyrics}
                  title="Buscar letra en .lrc/tags locales o LRCLIB"
                >
                  <Search size={12} /> {capturingLyrics ? "Buscando..." : "Capturar Letra"}
                </button>
                <button
                  type="button"
                  className="btn-enrich-track"
                  onClick={() => {
                    setLyricsExpanded(true);
                    setEditingManualLyrics((v) => !v);
                  }}
                  disabled={capturingLyrics || analyzingLyrics}
                  title="Buscar en Genius o pegar/editar letra manualmente"
                >
                  <Edit3 size={12} /> {editingManualLyrics ? "Ver Letra" : "Editar / Pegar"}
                </button>
                {lyricsData?.plain_lyrics && (
                  <button
                    type="button"
                    className="btn-enrich-track"
                    onClick={handleAnalyzeLyrics}
                    disabled={analyzingLyrics || capturingLyrics}
                    title="Extraer macro-tema, sub-temas y resumen con LLM local"
                  >
                    <Brain size={12} /> {analyzingLyrics ? "Analizando..." : "Analizar Temas"}
                  </button>
                )}
              </div>
            )}
          </div>

          {lyricsExpanded && (
            <div className="inspector-lyrics-body">
              {isDemo ? (
                <p className="section-caption">
                  Modo Galaxia Demo activo. Conecta tu biblioteca real en la pestaña 2 para capturar letras .LRC y analizarlas con IA.
                </p>
              ) : (
                <>
                  <div className="lyrics-status-badges">
                    <span className={`lyric-status-chip st-${lyricsData?.lyrics_status || "pending"}`}>
                      {lyricsData?.is_synced
                        ? "Sincronizada (.LRC)"
                        : lyricsData?.lyrics_status === "found"
                        ? "Letra disponible"
                        : lyricsData?.lyrics_status === "instrumental"
                        ? "Instrumental"
                        : lyricsData?.lyrics_status === "not_found"
                        ? "Sin letra encontrada"
                        : "Pendiente de captura"}
                    </span>
                    {lyricsData?.source && (
                      <span className="badge-tech">{formatLyricsSourceLabel(lyricsData.source)}</span>
                    )}
                    {lyricsData?.language && (
                      <span className="badge-tech">{lyricsData.language.toUpperCase()}</span>
                    )}
                    {lyricsData?.macro_theme_name && (
                      <span
                        className={`lyric-macro-pill ${lyricsMacroColor ? "has-macro-theme" : ""}`}
                        style={
                          lyricsThemeVars ?? {
                            borderColor: "#38bdf8",
                            color: "#38bdf8",
                          }
                        }
                      >
                        <span
                          className="mts-dot-sm"
                          style={{ backgroundColor: lyricsMacroColor || "#38bdf8" }}
                        />
                        {lyricsData.macro_theme_name}
                      </span>
                    )}
                  </div>

                  {lyricsMsg && <div className="lyrics-inline-msg">{lyricsMsg}</div>}

                  {lyricsData?.llm_status === "analyzed" && (
                    <div
                      className={`inspector-theme-card ${lyricsMacroColor ? "has-macro-theme" : ""}`}
                      style={lyricsThemeVars}
                    >
                      {lyricsData.summary && <p className="theme-summary">{lyricsData.summary}</p>}
                      <div className="theme-metrics-row">
                        {lyricsData.emotional_tone && (
                          <span className="theme-tone-pill">Tono: {lyricsData.emotional_tone}</span>
                        )}
                        {lyricsData.lyric_valence !== null && lyricsData.lyric_valence !== undefined && (
                          <span className="theme-num-pill">
                            Valencia: {lyricsData.lyric_valence >= 0 ? "+" : ""}
                            {lyricsData.lyric_valence.toFixed(2)}
                          </span>
                        )}
                        {lyricsData.poetic_density !== null && lyricsData.poetic_density !== undefined && (
                          <span className="theme-num-pill">
                            Poeticidad: {(lyricsData.poetic_density * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>
                      {lyricsData.sub_topics && lyricsData.sub_topics.length > 0 && (
                        <div className="theme-subtopics-row">
                          {lyricsData.sub_topics.map((st, idx) => (
                            <span key={`${st}-${idx}`} className="subtopic-chip">
                              #{st}
                            </span>
                          ))}
                        </div>
                      )}
                      {lyricsData.key_quote && (
                        <blockquote className="theme-quote">
                          <Quote size={12} /> «{lyricsData.key_quote}»
                        </blockquote>
                      )}
                    </div>
                  )}

                  {lyricsData?.album_profile && (
                    <div
                      className={`inspector-theme-card album-context-card ${
                        albumMacroColor ? "has-macro-theme" : ""
                      }`}
                      style={albumThemeVars}
                    >
                      <div className="theme-metrics-pills">
                        <span className="theme-tone-pill">
                          Álbum: {lyricsData.album_profile.album_name}
                          {lyricsData.album_profile.track_order > 0
                            ? ` (Pista ${lyricsData.album_profile.track_order}/${lyricsData.album_profile.track_count})`
                            : ""}
                        </span>
                        {lyricsData.album_profile.cohesion_score !== null &&
                          lyricsData.album_profile.cohesion_score !== undefined && (
                            <span className="theme-num-pill">
                              Cohesión: {(lyricsData.album_profile.cohesion_score * 100).toFixed(0)}%
                            </span>
                          )}
                      </div>
                      {lyricsData.album_profile.role_in_album && (
                        <p className="theme-summary">
                          <strong>Rol en el disco:</strong> {lyricsData.album_profile.role_in_album}
                        </p>
                      )}
                      {lyricsData.album_profile.concept_summary && (
                        <p className="theme-summary" style={{ opacity: 0.85 }}>
                          {lyricsData.album_profile.concept_summary}
                        </p>
                      )}
                    </div>
                  )}

                  {editingManualLyrics ? (
                    <ManualLyricsEditor
                      trackId={selectedSummary.id}
                      artist={selectedSummary.artist}
                      title={selectedSummary.title}
                      initialPlainLyrics={lyricsData?.plain_lyrics}
                      initialSyncedLrc={lyricsData?.synced_lrc}
                      canAnalyzeLlm={true}
                      compact={true}
                      onSaved={(updated, analyzedWithLlm, warningMessage) => {
                        setLyricsOverride(updated);
                        setEditingManualLyrics(false);
                        setLyricsMsg(
                          warningMessage
                            ? warningMessage
                            : analyzedWithLlm
                              ? "Letra guardada y analizada con IA."
                              : updated.lyrics_status === "instrumental"
                                ? "Marcada como pista instrumental."
                                : "Letra guardada manualmente."
                        );
                      }}
                      onCancel={() => setEditingManualLyrics(false)}
                    />
                  ) : parsedLrc.length > 0 ? (
                    <div ref={lrcScrollRef} className="lrc-karaoke-box">
                      {parsedLrc.map((ln, idx) => {
                        const isActive = idx === activeLrcIndex;
                        return (
                          <button
                            key={`${ln.timeSec}-${idx}`}
                            type="button"
                            data-lrc-idx={idx}
                            className={`lrc-line-btn ${isActive ? "active" : ""}`}
                            onClick={() =>
                              setSeekRequest({ timeSec: ln.timeSec, nonce: Date.now() })
                            }
                            title="Saltar a este verso"
                          >
                            <span className="lrc-ts">{ln.timeTag}</span>
                            <span className="lrc-txt">{ln.text}</span>
                          </button>
                        );
                      })}
                    </div>
                  ) : lyricsData?.plain_lyrics ? (
                    <pre className="plain-lyrics-box">
                      {stripLrcTimestamps(lyricsData.plain_lyrics)}
                    </pre>
                  ) : null}
                </>
              )}
            </div>
          )}
        </section>

        {/* Tu Huella Personal: Historial de Escucha Last.fm & Plex */}
        {!isDemo && (
          <section className="inspector-section inspector-lastfm-section">
            <div className="section-header-row">
              <h4>
                <Star size={15} /> Tu Huella de Escucha
              </h4>
              {userRating > 0 && (
                <span className="badge-plex-rating">{formatPlexStars(userRating)}</span>
              )}
            </div>
            <div className="meta-grid">
              <div className="meta-item">
                <span className="meta-label">Scrobbles Last.fm</span>
                <span className="meta-val">
                  {playCount > 0 ? `${playCount.toLocaleString("es-ES")} escuchas` : "0 (Joya olvidada)"}
                </span>
              </div>
              <div className="meta-item">
                <span className="meta-label">Última Reproducción</span>
                <span className="meta-val">{formatScrobbleDate(lastPlayedAt)}</span>
              </div>
              {fileAddedAt && (
                <div className="meta-item">
                  <span className="meta-label">Añadida a la Librería</span>
                  <span className="meta-val">{formatScrobbleDate(fileAddedAt)}</span>
                </div>
              )}
              {plexViewCount > 0 && (
                <div className="meta-item">
                  <span className="meta-label">Reproducciones Plex</span>
                  <span className="meta-val">{plexViewCount.toLocaleString("es-ES")}</span>
                </div>
              )}
            </div>
            {recentScrobbles.length > 0 && (
              <div className="recent-scrobbles-box">
                <div className="recent-scrobbles-title">
                  <History size={12} /> Últimas escuchas registradas:
                </div>
                <div className="recent-scrobbles-chips">
                  {recentScrobbles.slice(0, 8).map((sc) => (
                    <span key={sc.id} className="scrobble-date-chip">
                      {formatScrobbleDate(sc.timestamp_iso)}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </section>
        )}

        {/* Sección de Tags y Procedencia Multiorigen (TASK-002 / TASK-003) */}
        <section className="inspector-section inspector-tags-section">
          <div className="section-header-row">
            <h4>
              <Tag size={15} /> Etiquetas y Procedencia (Multi-Origen)
            </h4>
            {!isDemo && (
              <button
                type="button"
                className="btn-enrich-track"
                onClick={handleEnrichOnline}
                disabled={enriching}
                title="Consultar MusicBrainz y Last.fm para esta pista"
              >
                <Globe size={13} />
                <span>{enriching ? "Consultando..." : "Buscar Tags Online"}</span>
              </button>
            )}
          </div>

          {/* Estado de enriquecimiento y enlaces */}
          <div className="provenance-status-row">
            {detail?.macro_genre && (
              <span
                className="prov-source-badge"
                style={{
                  borderColor: `${MACRO_GENRE_COLOR_BY_ID[detail.macro_genre_id || 0] || "#38bdf8"}66`,
                  background: `${MACRO_GENRE_COLOR_BY_ID[detail.macro_genre_id || 0] || "#38bdf8"}18`,
                }}
                title="Macro-género limpio normalizado por LM Studio (capa independiente del tag original)"
              >
                Taxonomía IA:{" "}
                <strong style={{ color: MACRO_GENRE_COLOR_BY_ID[detail.macro_genre_id || 0] || "#38bdf8" }}>
                  {detail.macro_genre}
                </strong>
                {detail.clean_subgenres && detail.clean_subgenres.length > 0
                  ? ` · ${detail.clean_subgenres.join(" / ")}`
                  : ""}
              </span>
            )}
            <span className="prov-source-badge">
              Fuente de Género:{" "}
              <strong>
                {detail?.external_metadata?.effective?.source_used === "online_musicbrainz"
                  ? "MusicBrainz"
                  : detail?.external_metadata?.effective?.source_used === "online_lastfm"
                  ? "Last.fm"
                  : detail?.external_metadata?.effective?.source_used === "neural_clap"
                  ? "IA CLAP (Zero-Shot)"
                  : "Metadatos Locales"}
              </strong>
            </span>
            {detail?.external_metadata?.mbid && (
              <a
                href={
                  detail.external_metadata.musicbrainz_url ||
                  `https://musicbrainz.org/recording/${detail.external_metadata.mbid}`
                }
                target="_blank"
                rel="noreferrer"
                className="mbid-link"
                title="Ver grabación oficial en MusicBrainz"
              >
                <ExternalLink size={12} /> MusicBrainz MBID
              </a>
            )}
          </div>

          {/* Nube de Tags con código de colores según procedencia */}
          <div className="tags-cloud">
            {detail?.external_metadata?.combined_tags &&
            detail.external_metadata.combined_tags.length > 0 ? (
              detail.external_metadata.combined_tags.map((t, idx) => {
                const src = t.source || "local";
                return (
                  <span key={`${t.name}-${idx}`} className={`tag-chip tag-src-${src}`}>
                    <span className="tag-src-dot" />
                    <span className="tag-name">{t.name}</span>
                    {t.weight !== undefined && t.weight > 0 && (
                      <span className="tag-weight">{t.weight}%</span>
                    )}
                  </span>
                );
              })
            ) : (
              <div className="empty-tags-note">
                Sin etiquetas comunitarias online registradas. Pulsa &laquo;Buscar Tags Online&raquo; para consultar MusicBrainz.
              </div>
            )}
          </div>
        </section>

        {/* 5 Gemelos Sónicos (Similitud Acústica Absoluta) */}
        <section className="inspector-section saa-inspector-section">
          <h4>
            <Radio size={15} /> 5 Gemelos Sónicos
          </h4>
          <p className="section-caption">
            Las 5 canciones de tu biblioteca acústicamente más afines en el espacio Ultra-Híbrido. Haz clic para escucharlas e inspeccionarlas.
          </p>

          {loadingSimilarity ? (
            <div className="loading-inline">Buscando gemelos sónicos...</div>
          ) : similarityData ? (
            <div className="saa-container">
              <div className="saa-group">
                <div className="saa-group-header closest">
                  <TrendingUp size={14} />
                  <span>Afinidad Sonora Más Cercana</span>
                </div>
                <div className="saa-list">
                  {similarityData.closest.map((t, idx) => {
                    const matchedNode = nodesById.get(t.id);
                    const canOpenDirectly = Boolean(onSelectTrack && matchedNode);
                    return (
                      <div
                        key={t.id}
                        className={`saa-card closest${canOpenDirectly ? " is-clickable" : ""}`}
                        onClick={
                          canOpenDirectly && matchedNode
                            ? () => onSelectTrack!(matchedNode)
                            : undefined
                        }
                        title={
                          canOpenDirectly
                            ? `Abrir "${t.title}" en el inspector`
                            : undefined
                        }
                      >
                        <div className="saa-card-row">
                          <TrackArtwork
                            trackId={t.id}
                            size="sm"
                            pixelSize={38}
                            isDemo={isDemo}
                            alt={`${t.artist} — ${t.title}`}
                          />
                          <div className="saa-card-body">
                            <div className="saa-card-top">
                              <span className="badge-similarity high">
                                #{idx + 1} · {t.similarity_pct.toFixed(1)}% match
                              </span>
                              <span className="badge-fmt">{t.format}</span>
                            </div>
                            <div className="saa-card-title" title={t.title}>
                              {t.title}
                            </div>
                            <div className="saa-card-artist">
                              {t.artist}
                              {t.genre ? (
                                <>
                                  {" "}· <em>{t.genre}</em>
                                </>
                              ) : null}
                            </div>
                          </div>
                          <button
                            type="button"
                            className="btn-locate-track"
                            onClick={(e) => {
                              e.stopPropagation();
                              onLocateTrack(t.id);
                            }}
                            title="Localizar y volar hacia este tema en el mapa 3D"
                          >
                            <Crosshair size={12} /> Localizar
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          ) : (
            <div className="loading-inline">Selecciona una pista para descubrir sus gemelos sónicos.</div>
          )}
        </section>
      </div>
    </aside>
  );
};
