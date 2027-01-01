import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  Cpu,
  Database,
  FastForward,
  FolderSearch,
  Globe,
  Image as ImageIcon,
  Loader2,
  Orbit,
  Pause,
  Sparkles,
  Zap,
} from "lucide-react";
import {
  ArtworkPrecacheStatusResponse,
  LyricsSettingsResponse,
  PipelinePhaseInfo,
  PipelineStatusResponse,
} from "../../types";

interface PipelineFlowchartProps {
  status: PipelineStatusResponse | null;
  artworkStatus?: ArtworkPrecacheStatusResponse | null;
  overallProgress: number;
  isDisconnected?: boolean;
  isServerBusy?: boolean;
  includeLyricsRag?: boolean;
  includeLyricsLlm?: boolean;
  lyricsSettings?: LyricsSettingsResponse | null;
  onNavigateToLyrics?: () => void;
}

function formatSecs(sec?: number | null): string {
  if (sec === undefined || sec === null || sec <= 0) return "--";
  if (sec < 60) return `~${Math.round(sec)}s`;
  const mins = Math.floor(sec / 60);
  const remSec = Math.round(sec % 60);
  if (mins < 60) {
    return remSec > 0 && mins < 10 ? `~${mins}m ${remSec}s` : `~${mins} min`;
  }
  const hours = Math.floor(mins / 60);
  const remMin = mins % 60;
  return `~${hours}h ${remMin}m`;
}

export const PipelineFlowchart: React.FC<PipelineFlowchartProps> = ({
  status,
  artworkStatus = null,
  overallProgress,
  isDisconnected = false,
  isServerBusy = false,
  includeLyricsRag = false,
  includeLyricsLlm = true,
  lyricsSettings = null,
  onNavigateToLyrics,
}) => {
  const phases = status?.phases ?? {};
  const currentPhaseId = status?.current_phase_id ?? "idle";
  const isMasterRunning = status?.state === "RUNNING";
  const isMasterPaused = status?.state === "PAUSED";
  const isMasterCompleted = status?.state === "COMPLETED";

  const trackRef = useRef<HTMLDivElement | null>(null);
  const nodeRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const prevActivePhaseRef = useRef<string | null>(null);
  const [scrollState, setScrollState] = useState({
    canScrollLeft: false,
    canScrollRight: false,
  });

  const updateScrollState = useCallback(() => {
    const el = trackRef.current;
    if (!el) return;
    const maxScroll = el.scrollWidth - el.clientWidth;
    const nextLeft = el.scrollLeft > 4;
    const nextRight = maxScroll - el.scrollLeft > 4;
    setScrollState((prev) =>
      prev.canScrollLeft === nextLeft && prev.canScrollRight === nextRight
        ? prev
        : { canScrollLeft: nextLeft, canScrollRight: nextRight }
    );
  }, []);

  const scrollByCards = useCallback((direction: -1 | 1) => {
    const el = trackRef.current;
    if (!el) return;
    const step = Math.max(280, Math.round(el.clientWidth * 0.55));
    el.scrollBy({ left: direction * step, behavior: "smooth" });
  }, []);

  const isPrecacheActive =
    artworkStatus?.state === "RUNNING" ||
    artworkStatus?.state === "PAUSED" ||
    artworkStatus?.state === "STOPPING";
  const isPipelineAudioActive =
    currentPhaseId === "audio_analysis" && (isMasterRunning || isMasterPaused);
  const isArtworkLiveUpdating = Boolean(isPrecacheActive || isPipelineAudioActive);

  const artSummary = artworkStatus?.summary;
  const pipeCounts = status?.library_counts;
  const audioPhase = phases?.audio_analysis;

  const artTotalTracks =
    (isPrecacheActive ? artSummary?.total_tracks : pipeCounts?.total_tracks ?? artSummary?.total_tracks) ?? 0;

  const artCachedTotal = isPrecacheActive
    ? artSummary?.cached_total ?? 0
    : isPipelineAudioActive
    ? Math.max(
        pipeCounts?.artwork_cached_total ?? 0,
        audioPhase?.artwork_cached_total ?? 0,
        artSummary?.cached_total ?? 0
      )
    : artSummary?.cached_total ??
      pipeCounts?.artwork_cached_total ??
      audioPhase?.artwork_cached_total ??
      0;

  const artCachedFound = isPrecacheActive
    ? artSummary?.cached_found ?? 0
    : isPipelineAudioActive
    ? Math.max(
        pipeCounts?.artwork_cached_found ?? 0,
        audioPhase?.artwork_cached_found ?? 0,
        artSummary?.cached_found ?? 0
      )
    : artSummary?.cached_found ??
      pipeCounts?.artwork_cached_found ??
      audioPhase?.artwork_cached_found ??
      0;

  const artCachedNone = isPrecacheActive
    ? artSummary?.cached_none ?? 0
    : isPipelineAudioActive
    ? Math.max(pipeCounts?.artwork_cached_none ?? 0, artSummary?.cached_none ?? 0)
    : artSummary?.cached_none ?? pipeCounts?.artwork_cached_none ?? 0;

  const artUnique = isPrecacheActive
    ? artSummary?.unique_artworks ?? 0
    : isPipelineAudioActive
    ? Math.max(pipeCounts?.artwork_unique ?? 0, artSummary?.unique_artworks ?? 0)
    : artSummary?.unique_artworks ?? pipeCounts?.artwork_unique ?? 0;

  const lyricsPhase = phases?.lyrics_rag;
  const lyricsSummary = status?.lyrics_summary;
  const lyricsFound = lyricsPhase?.lyrics_found ?? lyricsSummary?.lyrics_found ?? 0;
  const lyricsSynced = lyricsPhase?.lyrics_synced ?? lyricsSummary?.lyrics_synced ?? 0;
  const lyricsPending = lyricsPhase?.lyrics_pending ?? lyricsSummary?.lyrics_pending ?? 0;
  const llmAnalyzed = lyricsPhase?.llm_analyzed ?? lyricsSummary?.llm_analyzed ?? 0;
  const llmPending = lyricsPhase?.llm_pending ?? lyricsSummary?.llm_pending ?? 0;
  const topicsCount = lyricsPhase?.total_topics ?? lyricsSummary?.total_topics ?? 0;
  const macroCount = lyricsPhase?.macro_themes_populated ?? lyricsSummary?.macro_themes_populated ?? 0;
  const albumsAnalyzed = lyricsPhase?.albums_analyzed ?? lyricsSummary?.albums_analyzed ?? 0;
  const albumsEligible = lyricsPhase?.albums_eligible ?? lyricsSummary?.albums_eligible ?? 0;

  const isLyricsLiveUpdating =
    currentPhaseId === "lyrics_rag" && (isMasterRunning || isMasterPaused);
  const effectiveLyricsLlm =
    isMasterRunning || isMasterPaused
      ? Boolean(status?.include_lyrics_llm ?? includeLyricsLlm)
      : includeLyricsLlm;
  const showLyricsLiveBadge =
    (pipeCounts?.total_tracks ?? 0) > 0 || lyricsFound > 0 || llmAnalyzed > 0;

  useEffect(() => {
    updateScrollState();
    const el = trackRef.current;
    const resizeObserver =
      typeof ResizeObserver !== "undefined" && el
        ? new ResizeObserver(() => updateScrollState())
        : null;
    if (el && resizeObserver) {
      resizeObserver.observe(el);
    }
    window.addEventListener("resize", updateScrollState);
    return () => {
      resizeObserver?.disconnect();
      window.removeEventListener("resize", updateScrollState);
    };
  }, [updateScrollState, artTotalTracks, showLyricsLiveBadge]);

  useEffect(() => {
    const activeId = isMasterRunning || isMasterPaused ? currentPhaseId : null;
    if (!activeId || activeId === "idle") {
      prevActivePhaseRef.current = null;
      return;
    }
    if (prevActivePhaseRef.current === activeId) {
      return;
    }
    prevActivePhaseRef.current = activeId;
    nodeRefs.current[activeId]?.scrollIntoView({
      behavior: "smooth",
      block: "nearest",
      inline: "center",
    });
  }, [currentPhaseId, isMasterRunning, isMasterPaused]);

  const lyricsSubtitleText =
    (isLyricsLiveUpdating || lyricsPhase?.substep === "llm_unavailable") && lyricsPhase?.subtitle
      ? lyricsPhase.subtitle
      : effectiveLyricsLlm
      ? "LRCLIB + LM Studio · Temas & RAG"
      : "Local (.lrc) + LRCLIB · FTS5";

  const lyricsTooltipText = [
    `${lyricsFound.toLocaleString("es-ES")} letras (${lyricsSynced.toLocaleString("es-ES")} .LRC) · ${lyricsPending.toLocaleString("es-ES")} pendientes`,
    `${llmAnalyzed.toLocaleString("es-ES")} analizadas por LLM · ${llmPending.toLocaleString("es-ES")} pendientes IA`,
    `${topicsCount.toLocaleString("es-ES")} sub-temas · ${macroCount}/19 Macro-Temas · ${albumsAnalyzed}/${albumsEligible} álbumes`,
    lyricsSettings?.ollama_reachable
      ? `LM Studio / Ollama conectado (${lyricsSettings.ollama_model || "modelo listo"})`
      : "LM Studio / Ollama sin conexión detectada",
    lyricsPhase?.note ? `Nota: ${lyricsPhase.note}` : "",
    onNavigateToLyrics ? "Haz clic para abrir Letras & RAG" : "",
  ]
    .filter(Boolean)
    .join(" · ");

  const nodesConfig: Array<{
    id: string;
    title: string;
    subtitle: string;
    icon: React.ReactNode;
    techBadge: string;
    speedHint?: string;
  }> = [
    {
      id: "scanning",
      title: "1. Escaneo I/O",
      subtitle: "Detección & Hashes",
      icon: <FolderSearch size={18} />,
      techBadge: "SQLite WAL",
      speedHint: "I/O Disco",
    },
    {
      id: "audio_analysis",
      title: "2. Audio DSP & IA",
      subtitle: `Preset ${status?.preset || "DEEP"} · + Carátulas WebP`,
      icon: <Cpu size={18} />,
      techBadge: "CPU + GPU CUDA",
      speedHint: status?.preset === "FAST" ? "~22 t/s" : "~4.0 t/s",
    },
    {
      id: "enrichment",
      title: "3. Tags Online",
      subtitle: "MusicBrainz & Last.fm",
      icon: <Globe size={18} />,
      techBadge: "Async Keep-Alive + MB/LFM",
      speedHint: "~1.4 tracks/s",
    },
    {
      id: "projections",
      title: "4. Mapa 3D",
      subtitle: "UMAP 3D Ultra-Híbrido",
      icon: <Orbit size={18} />,
      techBadge: "k-NN GPU CUDA + UMAP",
      speedHint: "Espacio Unificado",
    },
    {
      id: "constellations",
      title: "5. Constelaciones",
      subtitle: "HDBSCAN 3D & Cascos P85",
      icon: <Sparkles size={18} />,
      techBadge: "KDTree 3D + CLAP Zero-Shot",
      speedHint: "Compresión gzip",
    },
    {
      id: "lyrics_rag",
      title: "6. Letras & RAG",
      subtitle: lyricsSubtitleText,
      icon: <BookOpen size={18} />,
      techBadge: effectiveLyricsLlm ? "LM Studio + E5 RAG" : "LRCLIB + FTS5 RAG",
      speedHint: effectiveLyricsLlm ? "Opcional · VRAM libre" : "Opcional · ~2.5 t/s",
    },
  ];

  return (
    <div className="flowchart-container">
      <div className="flowchart-header">
        <div className="flowchart-title-block">
          <div className="flowchart-pulse-dot" />
          <h3 className="flowchart-title">Diagrama de Flujo del Pipeline Unificado</h3>
          <span className="flowchart-subtitle">
            {isDisconnected
              ? "⚠️ Esperando respuesta del servidor (alta carga o procesador saturado) · Avances seguros en SQLite WAL"
              : isServerBusy
              ? "⚡ Procesando algoritmos en CPU/GPU · Telemetría en tiempo real"
              : isMasterRunning
              ? "Ejecución continua en tiempo real · 0 esperas en visualizador"
              : isMasterPaused
              ? "Pipeline en pausa · Progreso retenido en SQLite WAL"
              : isMasterCompleted
              ? "Pipeline completado con éxito · Toda la galaxia lista"
              : "Listo para iniciar · Todas las fases orquestadas"}
          </span>
        </div>

        <div className="flowchart-header-metrics">
          <div className="metric-pill">
            <Clock size={14} />
            <span>Transcurrido: {formatSecs(status?.elapsed_seconds)}</span>
          </div>
          {status?.eta_seconds !== undefined && status.eta_seconds !== null && status.eta_seconds > 0 && (
            <div className="metric-pill eta-pill">
              <Zap size={14} />
              <span>ETA Total: <strong>{formatSecs(status.eta_seconds)}</strong></span>
            </div>
          )}
          {(scrollState.canScrollLeft || scrollState.canScrollRight) && (
            <div className="flowchart-scroll-controls">
              <button
                type="button"
                className="flowchart-scroll-btn"
                aria-label="Desplazar fases a la izquierda"
                onClick={() => scrollByCards(-1)}
                disabled={!scrollState.canScrollLeft}
              >
                <ChevronLeft size={14} />
              </button>
              <button
                type="button"
                className="flowchart-scroll-btn"
                aria-label="Desplazar fases a la derecha"
                onClick={() => scrollByCards(1)}
                disabled={!scrollState.canScrollRight}
              >
                <ChevronRight size={14} />
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Tira visual de nodos y conectores */}
      <div
        className={`flowchart-scroll-viewport${scrollState.canScrollLeft ? " can-scroll-left" : ""}${
          scrollState.canScrollRight ? " can-scroll-right" : ""
        }`}
      >
        <div ref={trackRef} className="flowchart-track" onScroll={updateScrollState}>
        {nodesConfig.map((node, index) => {
          const phaseData: PipelinePhaseInfo | undefined = phases[node.id];
          const defaultIdleState =
            node.id === "lyrics_rag" && !includeLyricsRag ? "skipped" : "pending";
          const rawState = phaseData?.state ?? (isMasterCompleted ? "completed" : defaultIdleState);
          const isCurrent = currentPhaseId === node.id && (isMasterRunning || isMasterPaused);
          const isCompleted = rawState === "completed" || (isMasterCompleted && rawState !== "skipped");
          const isSkipped = rawState === "skipped";
          const isPending = rawState === "pending" && !isCurrent && !isCompleted;

          const pct = isCompleted ? 100 : Math.min(99.9, Math.max(0, phaseData?.progress_pct ?? 0));
          const speed = phaseData?.speed;
          const isLyricsClickable = node.id === "lyrics_rag" && Boolean(onNavigateToLyrics);

          return (
            <React.Fragment key={node.id}>
              {/* NODO */}
              <div
                ref={(el) => {
                  nodeRefs.current[node.id] = el;
                }}
                className={`flowchart-node ${
                  isCurrent
                    ? isMasterPaused
                      ? "node-paused"
                      : "node-running"
                    : isCompleted
                    ? "node-completed"
                    : isSkipped
                    ? "node-skipped"
                    : "node-pending"
                }${isLyricsClickable ? " is-clickable" : ""}`}
                onClick={isLyricsClickable ? onNavigateToLyrics : undefined}
                onKeyDown={
                  isLyricsClickable
                    ? (e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          onNavigateToLyrics?.();
                        }
                      }
                    : undefined
                }
                role={isLyricsClickable ? "button" : undefined}
                tabIndex={isLyricsClickable ? 0 : undefined}
                title={node.id === "lyrics_rag" ? lyricsTooltipText : undefined}
              >
                {/* Glow de fondo para nodo activo */}
                {isCurrent && <div className="node-glow-ambient" />}

                <div className="node-top-row">
                  <div className="node-icon-wrapper">
                    {isCurrent ? (
                      isDisconnected ? (
                        <AlertCircle size={16} className="text-red-400" />
                      ) : isMasterPaused ? (
                        <Pause size={16} className="text-amber animate-pulse" />
                      ) : (
                        <Loader2 size={16} className="text-cyan animate-spin" />
                      )
                    ) : isCompleted ? (
                      <Check size={16} className="text-emerald" />
                    ) : isSkipped ? (
                      <FastForward size={14} className="text-muted" />
                    ) : (
                      node.icon
                    )}
                  </div>

                  <span className="node-tech-tag">{node.techBadge}</span>
                </div>

                <div className="node-main-info">
                  <span className="node-title">{node.title}</span>
                  <span className="node-subtitle">{node.subtitle}</span>
                  {node.id === "audio_analysis" && artTotalTracks > 0 && (
                    <span
                      className={`node-artwork-live ${isArtworkLiveUpdating ? "is-updating" : ""}`}
                      title={`${artCachedFound.toLocaleString("es-ES")} con portada · ${artCachedNone.toLocaleString("es-ES")} sin arte · ${artUnique.toLocaleString("es-ES")} previews WebP únicas en caché`}
                    >
                      <ImageIcon size={11} />
                      <span>
                        Carátulas: {artCachedTotal.toLocaleString("es-ES")} /{" "}
                        {artTotalTracks.toLocaleString("es-ES")}
                      </span>
                    </span>
                  )}
                  {node.id === "lyrics_rag" && showLyricsLiveBadge && (
                    <span
                      className={`node-lyrics-live ${isLyricsLiveUpdating ? "is-updating" : ""}`}
                      title={lyricsTooltipText}
                    >
                      <BookOpen size={11} />
                      <span>
                        Letras: {lyricsFound.toLocaleString("es-ES")} · IA:{" "}
                        {llmAnalyzed.toLocaleString("es-ES")}
                      </span>
                    </span>
                  )}
                </div>

                {/* Barra de progreso interna y pie fijado al fondo */}
                <div className="node-footer-block">
                  <div className="node-progress-track">
                    <div
                      className={`node-progress-bar ${
                        isCompleted ? "bar-emerald" : isCurrent ? "bar-cyan" : ""
                      }`}
                      style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                    />
                  </div>

                  {/* Pie del nodo con métricas en vivo */}
                  <div className="node-bottom-row">
                    {isCurrent ? (
                      <>
                        <span className="node-pct-text">{Math.round(pct)}%</span>
                        <span className="node-speed-live">
                          {speed && speed > 0 ? `${speed.toFixed(1)} t/s` : node.speedHint}
                        </span>
                      </>
                    ) : isCompleted ? (
                      <>
                        <span className="node-status-badge badge-done">
                          <Check size={11} /> Listo
                        </span>
                        <span className="node-stat-dim">100%</span>
                      </>
                    ) : isSkipped ? (
                      <span className="node-status-badge badge-skipped">Omitido</span>
                    ) : (
                      <>
                        <span className="node-status-badge badge-queue">En cola</span>
                        <span className="node-stat-dim">{node.speedHint}</span>
                      </>
                    )}
                  </div>
                </div>
              </div>

              {/* CONECTOR ENTRE NODOS */}
              {index < nodesConfig.length - 1 && (
                <div
                  className={`flowchart-connector ${
                    isCompleted
                      ? "connector-completed"
                      : isCurrent
                      ? "connector-active"
                      : "connector-pending"
                  }`}
                >
                  <div className="connector-line" />
                  {isCurrent && !isMasterPaused && <div className="connector-energy-pulse" />}
                </div>
              )}
            </React.Fragment>
          );
        })}

        {/* NODO FINAL DE DESTINO: GALAXIA 3D LISTA */}
        <div className={`flowchart-connector ${isMasterCompleted ? "connector-completed" : "connector-pending"}`}>
          <div className="connector-line" />
        </div>

        <div
          className={`flowchart-node node-destination ${isMasterCompleted ? "dest-ready" : "dest-pending"}`}
        >
          <div className="node-icon-wrapper dest-icon">
            <CheckCircle2 size={20} />
          </div>
          <div className="node-main-info">
            <span className="node-title">Constelaciones 3D</span>
            <span className="node-subtitle">{isMasterCompleted ? "Mapa y biblioteca listos" : "En espera"}</span>
          </div>
        </div>
        </div>
      </div>
    </div>
  );
};
