import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeftRight,
  Dices,
  Download,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  Square,
  X,
  Zap,
} from "lucide-react";
import { apiClient } from "../../../api/client";
import { PlayerQueueItem, usePlayerState } from "../../../context/PlayerContext";
import {
  ExperimentTrackPickerItem,
  TrackTransitionResponse,
  TransitionModeType,
  TransitionTrackStepItem,
} from "../../../types";
import { TrackArtwork } from "../../common/TrackArtwork";

const MODE_OPTIONS: Array<{ value: TransitionModeType; label: string; hint: string }> = [
  {
    value: "hybrid",
    label: "Equilibrado (IA + DJ + Letras)",
    hint: "Combina MERT, CLAP, métricas DSP, BPM, Camelot y afinidad lírica E5.",
  },
  {
    value: "neural",
    label: "Timbre & Textura IA",
    hint: "Prioriza cercanía sónica pura mediante MERT 1024D, CLAP 512D y timbre DSP.",
  },
  {
    value: "dj_flow",
    label: "Flujo DJ (BPM & Camelot)",
    hint: "Prioriza progresión de tempo (incl. ½×/2×), rueda armónica Camelot y energía.",
  },
  {
    value: "lyrical_mood",
    label: "Emocional & Lírico",
    hint: "Prioriza trayectoria semántica de letras (E5), valencia emocional y atmósfera CLAP.",
  },
];

function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return "0:00";
  const total = Math.round(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) {
    return `${h}h ${m < 10 ? "0" : ""}${m}m`;
  }
  return `${m}:${s < 10 ? "0" : ""}${s}`;
}

interface EndpointPickerProps {
  role: "start" | "end";
  label: string;
  selectedTrack: ExperimentTrackPickerItem | null;
  onSelectTrack: (track: ExperimentTrackPickerItem) => void;
  oppositeLabel?: string;
  canFillOpposite?: boolean;
  isFillingOpposite?: boolean;
  onFillOpposite?: () => void;
}

const EndpointTrackPicker: React.FC<EndpointPickerProps> = ({
  role,
  label,
  selectedTrack,
  onSelectTrack,
  oppositeLabel,
  canFillOpposite = false,
  isFillingOpposite = false,
  onFillOpposite,
}) => {
  const [query, setQuery] = useState<string>("");
  const [results, setResults] = useState<ExperimentTrackPickerItem[]>([]);
  const [isOpen, setIsOpen] = useState<boolean>(false);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const boxRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    let cancelled = false;
    const timer = setTimeout(async () => {
      try {
        setIsLoading(true);
        const list = await apiClient.searchExperimentTracks(query, 24, false);
        if (!cancelled) {
          setResults(list);
        }
      } catch {
        if (!cancelled) {
          setResults([]);
        }
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    }, 200);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [query, isOpen]);

  useEffect(() => {
    const handleOutside = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) {
        setIsOpen(false);
      }
    };
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, []);

  return (
    <div
      ref={boxRef}
      className={`transition-picker-box ${role === "start" ? "is-start" : "is-end"}`}
    >
      <div className="transition-picker-head">
        <span className="role-dot">
          <span>{role === "start" ? "A ·" : "B ·"}</span>
          <span>{label}</span>
        </span>
        <div className="tx-head-actions">
          {onFillOpposite && oppositeLabel && (
            <button
              type="button"
              className="tx-opposite-btn"
              onClick={onFillOpposite}
              disabled={!canFillOpposite || isFillingOpposite}
              title={`Rellenar este bloque con la canción más distinta a la ${role === "start" ? "Destino (B)" : "Origen (A)"}. Pulsa de nuevo para probar otra alternativa.`}
            >
              <Zap size={11} />
              <span>{isFillingOpposite ? "Buscando..." : oppositeLabel}</span>
            </button>
          )}
          {selectedTrack && (
            <span className="tx-badge">
              {selectedTrack.bpm > 0 ? `${Math.round(selectedTrack.bpm)} BPM` : "Sin BPM"}
              {selectedTrack.camelot_code ? ` · ${selectedTrack.camelot_code}` : ""}
            </span>
          )}
        </div>
      </div>

      <div className="transition-search-wrap">
        <Search size={14} className="transition-search-icon" />
        <input
          type="text"
          className="transition-search-input"
          placeholder="Buscar por canción, artista, álbum, género o Camelot..."
          value={query}
          onFocus={() => setIsOpen(true)}
          onChange={(e) => {
            setQuery(e.target.value);
            setIsOpen(true);
          }}
        />
        {query && (
          <button
            type="button"
            className="transition-search-clear"
            onClick={() => setQuery("")}
            aria-label="Limpiar búsqueda"
          >
            <X size={13} />
          </button>
        )}
      </div>

      {isOpen && (
        <div className="transition-dropdown" role="listbox">
          {isLoading ? (
            <div className="transition-dropdown-sub" style={{ padding: "0.55rem 0.65rem" }}>
              Buscando en la biblioteca...
            </div>
          ) : results.length === 0 ? (
            <div className="transition-dropdown-sub" style={{ padding: "0.55rem 0.65rem" }}>
              Sin coincidencias para esa búsqueda.
            </div>
          ) : (
            results.map((item) => (
              <button
                key={item.id}
                type="button"
                className="transition-dropdown-item"
                onClick={() => {
                  onSelectTrack(item);
                  setIsOpen(false);
                }}
              >
                <TrackArtwork trackId={item.id} size="sm" pixelSize={34} alt={item.title} />
                <div className="transition-dropdown-meta">
                  <div className="transition-dropdown-title">{item.title}</div>
                  <div className="transition-dropdown-sub">
                    {item.artist}
                    {item.album ? ` · ${item.album}` : ""}
                    {item.bpm > 0 ? ` · ${Math.round(item.bpm)} BPM` : ""}
                    {item.camelot_code ? ` · ${item.camelot_code}` : ""}
                  </div>
                </div>
              </button>
            ))
          )}
        </div>
      )}

      {selectedTrack ? (
        <div className="transition-selected-card">
          <TrackArtwork
            trackId={selectedTrack.id}
            size="sm"
            pixelSize={46}
            alt={selectedTrack.title}
            clickablePreview
          />
          <div className="transition-selected-info">
            <div className="transition-selected-title">{selectedTrack.title}</div>
            <div className="transition-selected-artist">
              {selectedTrack.artist}
              {selectedTrack.album ? ` · ${selectedTrack.album}` : ""}
            </div>
            <div className="transition-badges-row">
              {(selectedTrack.genre || selectedTrack.macro_genre) && (
                <span className="tx-badge accent">
                  {selectedTrack.genre || selectedTrack.macro_genre}
                </span>
              )}
              {selectedTrack.year && <span className="tx-badge">{selectedTrack.year}</span>}
              {selectedTrack.has_mert && <span className="tx-badge emerald">MERT</span>}
              {selectedTrack.has_clap && <span className="tx-badge violet">CLAP</span>}
              {selectedTrack.has_lyrics && <span className="tx-badge amber">Letras E5</span>}
            </div>
          </div>
        </div>
      ) : (
        <div className="transition-dropdown-sub" style={{ padding: "0.35rem 0.2rem" }}>
          Selecciona una canción de tu biblioteca analizada.
        </div>
      )}
    </div>
  );
};

interface EvolutionChartProps {
  items: TransitionTrackStepItem[];
}

const TransitionEvolutionChart: React.FC<EvolutionChartProps> = ({ items }) => {
  const geometry = useMemo(() => {
    if (items.length < 2) return null;
    const width = 960;
    const height = 84;
    const padX = 18;
    const padY = 12;

    const validBpms = items.map((it) => it.bpm).filter((b) => b > 0);
    const minBpm = validBpms.length > 0 ? Math.min(...validBpms) : 60;
    const maxBpm = validBpms.length > 0 ? Math.max(...validBpms) : 160;
    const bpmSpan = Math.max(10, maxBpm - minBpm);

    const energyPts: string[] = [];
    const bpmPts: string[] = [];
    const dots: Array<{ x: number; ey: number; by: number | null; role: string; title: string }> = [];

    items.forEach((it, idx) => {
      const x = padX + (idx / Math.max(1, items.length - 1)) * (width - padX * 2);
      const eVal = Math.max(0, Math.min(1, it.energy));
      const ey = height - padY - eVal * (height - padY * 2);
      energyPts.push(`${x.toFixed(1)},${ey.toFixed(1)}`);

      let by: number | null = null;
      if (it.bpm > 0) {
        const bNorm = (it.bpm - minBpm) / bpmSpan;
        by = height - padY - bNorm * (height - padY * 2);
        bpmPts.push(`${x.toFixed(1)},${by.toFixed(1)}`);
      }
      dots.push({ x, ey, by, role: it.role, title: it.title });
    });

    return {
      width,
      height,
      energyLine: energyPts.join(" "),
      bpmLine: bpmPts.join(" "),
      dots,
      hasBpmLine: bpmPts.length >= 2,
    };
  }, [items]);

  if (!geometry) return null;

  return (
    <div className="transition-chart-wrap">
      <div className="transition-chart-legend">
        <span>Curva de transición (Origen A → Puentes → Destino B)</span>
        <span className="transition-legend-dots">
          <span className="tx-legend-item">
            <i className="tx-legend-swatch" style={{ background: "#38bdf8" }} /> Energía / Intensidad
          </span>
          {geometry.hasBpmLine && (
            <span className="tx-legend-item">
              <i className="tx-legend-swatch" style={{ background: "#f59e0b" }} /> BPM
            </span>
          )}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${geometry.width} ${geometry.height}`}
        style={{ width: "100%", height: "78px", display: "block" }}
        aria-label="Gráfica de evolución de energía y BPM"
      >
        <polyline
          fill="none"
          stroke="#38bdf8"
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeLinejoin="round"
          points={geometry.energyLine}
        />
        {geometry.hasBpmLine && (
          <polyline
            fill="none"
            stroke="#f59e0b"
            strokeWidth="2"
            strokeDasharray="4 3"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={geometry.bpmLine}
          />
        )}
        {geometry.dots.map((d, i) => (
          <g key={i}>
            <circle
              cx={d.x}
              cy={d.ey}
              r={d.role === "bridge" ? 3.5 : 4.8}
              fill={d.role === "start" ? "#38bdf8" : d.role === "end" ? "#a855f7" : "#e2e8f0"}
            >
              <title>{d.title}</title>
            </circle>
            {d.by !== null && (
              <circle cx={d.x} cy={d.by} r={2.8} fill="#f59e0b" opacity={0.9} />
            )}
          </g>
        ))}
      </svg>
    </div>
  );
};

export const TrackTransitionModule: React.FC = () => {
  const [startTrack, setStartTrack] = useState<ExperimentTrackPickerItem | null>(null);
  const [endTrack, setEndTrack] = useState<ExperimentTrackPickerItem | null>(null);
  const [steps, setSteps] = useState<number>(5);
  const [mode, setMode] = useState<TransitionModeType>("hybrid");
  const [avoidSameArtist, setAvoidSameArtist] = useState<boolean>(true);
  const [excludedIds, setExcludedIds] = useState<number[]>([]);

  const [result, setResult] = useState<TrackTransitionResponse | null>(null);
  const [isComputing, setIsComputing] = useState<boolean>(false);
  const [isRandomizing, setIsRandomizing] = useState<boolean>(false);
  const [fillingOppositeFor, setFillingOppositeFor] = useState<"start" | "end" | null>(null);
  const [oppositeHistory, setOppositeHistory] = useState<{
    start: { refKey: string; seenIds: number[] };
    end: { refKey: string; seenIds: number[] };
  }>({
    start: { refKey: "", seenIds: [] },
    end: { refKey: "", seenIds: [] },
  });
  const [isExporting, setIsExporting] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Reproductor global unificado (PlayerContext)
  const {
    activeItem: globalActiveItem,
    isPlaying: globalIsPlaying,
    playItem: playGlobalItem,
    playQueue: playGlobalQueue,
    stopAndClose: stopGlobalPlayer,
  } = usePlayerState();

  const playingTrackId =
    globalActiveItem?.scope === "local" && typeof globalActiveItem.trackId === "number"
      ? globalActiveItem.trackId
      : null;
  const isAudioPaused = !globalIsPlaying;

  const stopAudio = useCallback(() => {
    stopGlobalPlayer();
  }, [stopGlobalPlayer]);

  // Carga inicial de un par aleatorio para que el usuario pueda probar con 1 clic
  const handlePickRandomPair = useCallback(async () => {
    try {
      setIsRandomizing(true);
      setErrorMsg(null);
      const pair = await apiClient.searchExperimentTracks("", 2, true);
      if (pair.length >= 2) {
        setStartTrack(pair[0]);
        setEndTrack(pair[1]);
        setExcludedIds([]);
      } else if (pair.length === 1) {
        setStartTrack(pair[0]);
      }
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : "No se pudo obtener un par aleatorio.");
    } finally {
      setIsRandomizing(false);
    }
  }, []);

  useEffect(() => {
    handlePickRandomPair();
  }, [handlePickRandomPair]);

  const runTransition = useCallback(
    async (nextExcluded: number[]) => {
      if (!startTrack || !endTrack) return;
      if (startTrack.id === endTrack.id) {
        setErrorMsg("La canción de origen y destino deben ser distintas.");
        return;
      }
      try {
        setIsComputing(true);
        setErrorMsg(null);
        const res = await apiClient.computeTrackTransition({
          start_track_id: startTrack.id,
          end_track_id: endTrack.id,
          steps,
          mode,
          avoid_same_artist: avoidSameArtist,
          excluded_track_ids: nextExcluded,
        });
        setResult(res);
      } catch (err: unknown) {
        setErrorMsg(err instanceof Error ? err.message : "Error calculando la transición.");
      } finally {
        setIsComputing(false);
      }
    },
    [startTrack, endTrack, steps, mode, avoidSameArtist]
  );

  const handleSwapEndpoints = () => {
    const prevStart = startTrack;
    const prevEnd = endTrack;
    setStartTrack(prevEnd);
    setEndTrack(prevStart);
    setExcludedIds([]);
    setOppositeHistory({
      start: { refKey: "", seenIds: [] },
      end: { refKey: "", seenIds: [] },
    });
  };

  const handleFillOpposite = useCallback(
    async (targetRole: "start" | "end") => {
      const referenceTrack = targetRole === "end" ? startTrack : endTrack;
      const currentTarget = targetRole === "end" ? endTrack : startTrack;
      if (!referenceTrack) return;

      const refKey = `${referenceTrack.id}:${mode}:${avoidSameArtist}`;
      const prevHist = oppositeHistory[targetRole];
      const seenForRef = prevHist.refKey === refKey ? prevHist.seenIds : [];
      const excludeList = Array.from(
        new Set(
          currentTarget && currentTarget.id !== referenceTrack.id
            ? [...seenForRef, currentTarget.id]
            : seenForRef
        )
      );

      try {
        setFillingOppositeFor(targetRole);
        setErrorMsg(null);
        const res = await apiClient.fetchMostDissimilarTrack(
          referenceTrack.id,
          mode,
          avoidSameArtist,
          excludeList
        );
        if (targetRole === "end") {
          setEndTrack(res.track);
        } else {
          setStartTrack(res.track);
        }
        setExcludedIds([]);
        setOppositeHistory((prev) => ({
          ...prev,
          [targetRole]: {
            refKey,
            seenIds: [...excludeList, res.track.id],
          },
        }));
      } catch (err: unknown) {
        setErrorMsg(
          err instanceof Error
            ? err.message
            : "No se pudo encontrar la canción más distinta."
        );
      } finally {
        setFillingOppositeFor(null);
      }
    },
    [startTrack, endTrack, mode, avoidSameArtist, oppositeHistory]
  );

  const handleReplaceBridgeTrack = async (trackId: number) => {
    const nextExcluded = excludedIds.includes(trackId)
      ? excludedIds
      : [...excludedIds, trackId];
    setExcludedIds(nextExcluded);
    await runTransition(nextExcluded);
  };

  const handleResetExclusions = async () => {
    setExcludedIds([]);
    await runTransition([]);
  };

  const toQueueItem = useCallback((it: TransitionTrackStepItem): PlayerQueueItem => ({
    queueKey: `local-${it.track_id}`,
    scope: "local",
    trackId: it.track_id,
    artworkTrackId: it.track_id,
    title: it.title,
    artist: it.artist,
    album: it.album,
    durationSec: it.duration_sec,
  }), []);

  const handlePlayTrack = useCallback(
    (trackId: number) => {
      if (!result) return;
      const queueItems = result.items.map(toQueueItem);
      const idx = result.items.findIndex((it) => it.track_id === trackId);
      if (idx >= 0) {
        playGlobalQueue(queueItems, idx);
      } else {
        const found = queueItems.find((q) => q.trackId === trackId);
        if (found) playGlobalItem(found);
      }
    },
    [result, toQueueItem, playGlobalQueue, playGlobalItem]
  );

  const handleExportM3u8 = async () => {
    if (!result || result.items.length === 0) return;
    try {
      setIsExporting(true);
      const ids = result.items.map((it) => it.track_id);
      const safeTitle = `puente_${startTrack?.artist || "A"}_a_${endTrack?.artist || "B"}`.slice(0, 64);
      const blob = await apiClient.exportRecommendationsM3u(ids, safeTitle);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${safeTitle.replace(/[^a-zA-Z0-9_-]+/g, "_")}.m3u8`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : "No se pudo exportar el archivo .m3u8.");
    } finally {
      setIsExporting(false);
    }
  };

  const selectedModeHint = useMemo(
    () => MODE_OPTIONS.find((m) => m.value === mode)?.hint || "",
    [mode]
  );

  return (
    <div className="experiments-stage">
      <section className="transition-setup-card" aria-label="Configuración de puente sonoro">
        <div className="transition-endpoints-grid">
          <EndpointTrackPicker
            role="start"
            label="Canción Origen"
            selectedTrack={startTrack}
            onSelectTrack={(t) => {
              setStartTrack(t);
              setExcludedIds([]);
            }}
            oppositeLabel="Opuesta a B"
            canFillOpposite={Boolean(endTrack)}
            isFillingOpposite={fillingOppositeFor === "start"}
            onFillOpposite={() => handleFillOpposite("start")}
          />

          <div className="transition-mid-actions">
            <button
              type="button"
              className="tx-icon-btn"
              onClick={handleSwapEndpoints}
              disabled={!startTrack && !endTrack}
              title="Invertir origen y destino (B → A)"
            >
              <ArrowLeftRight size={14} />
              <span>Invertir</span>
            </button>
            <button
              type="button"
              className="tx-icon-btn"
              onClick={handlePickRandomPair}
              disabled={isRandomizing}
              title="Elegir dos canciones contrastadas al azar"
            >
              <Dices size={14} />
              <span>{isRandomizing ? "Buscando..." : "Par aleatorio"}</span>
            </button>
          </div>

          <EndpointTrackPicker
            role="end"
            label="Canción Destino"
            selectedTrack={endTrack}
            onSelectTrack={(t) => {
              setEndTrack(t);
              setExcludedIds([]);
            }}
            oppositeLabel="Opuesta a A"
            canFillOpposite={Boolean(startTrack)}
            isFillingOpposite={fillingOppositeFor === "end"}
            onFillOpposite={() => handleFillOpposite("end")}
          />
        </div>

        <div className="transition-controls-bar">
          <div className="transition-control-group">
            <div className="tx-field">
              <span className="tx-field-label">
                Canciones puente: <strong>{steps}</strong> ({steps + 2} pistas en total)
              </span>
              <div className="tx-steps-row">
                <input
                  type="range"
                  className="tx-steps-range"
                  min={1}
                  max={20}
                  value={steps}
                  onChange={(e) => setSteps(Math.max(1, Math.min(20, Number(e.target.value) || 1)))}
                />
                <input
                  type="number"
                  className="tx-steps-number"
                  min={1}
                  max={20}
                  value={steps}
                  onChange={(e) => setSteps(Math.max(1, Math.min(20, Number(e.target.value) || 1)))}
                  aria-label="Número de canciones puente"
                />
              </div>
            </div>

            <div className="tx-field" title={selectedModeHint}>
              <span className="tx-field-label">Criterio de transición</span>
              <select
                className="tx-mode-select"
                value={mode}
                onChange={(e) => setMode(e.target.value as TransitionModeType)}
              >
                {MODE_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <label className="tx-checkbox-label">
              <input
                type="checkbox"
                checked={avoidSameArtist}
                onChange={(e) => setAvoidSameArtist(e.target.checked)}
              />
              <span>Evitar repetir artistas</span>
            </label>
          </div>

          <div className="transition-actions-row">
            {excludedIds.length > 0 && (
              <button
                type="button"
                className="tx-icon-btn"
                onClick={handleResetExclusions}
                disabled={isComputing}
                title="Restablecer pistas puente descartadas"
              >
                <RotateCcw size={13} />
                <span>Restablecer descartes ({excludedIds.length})</span>
              </button>
            )}
            <button
              type="button"
              className="tx-primary-btn"
              onClick={() => runTransition(excludedIds)}
              disabled={isComputing || !startTrack || !endTrack || startTrack.id === endTrack.id}
            >
              <Sparkles size={15} />
              <span>{isComputing ? "Calculando ruta..." : "Generar transición"}</span>
            </button>
          </div>
        </div>
      </section>

      {errorMsg && (
        <div className="transition-error-banner" role="alert">
          {errorMsg}
        </div>
      )}

      {result && (
        <section className="transition-results-card" aria-label="Secuencia generada">
          <div className="transition-summary-bar">
            <div className="transition-kpis">
              <div className="tx-kpi-pill">
                <span>Similitud directa A↔B</span>
                <strong>{Math.round(result.direct_similarity * 100)}%</strong>
              </div>
              <div className="tx-kpi-pill">
                <span>Fluidez media paso a paso</span>
                <strong>{Math.round(result.mean_step_coherence * 100)}%</strong>
              </div>
              <div className="tx-kpi-pill">
                <span>Duración total ({result.items.length} pistas)</span>
                <strong>{formatDuration(result.total_duration_sec)}</strong>
              </div>
              <div className="tx-kpi-pill">
                <span>Señales usadas ({result.execution_time_ms.toFixed(0)} ms)</span>
                <strong>{result.modalities_used.join(" · ")}</strong>
              </div>
            </div>

            <div className="transition-actions-row">
              <button
                type="button"
                className="tx-icon-btn"
                onClick={() => {
                  if (playingTrackId !== null && !isAudioPaused) {
                    stopAudio();
                  } else if (result.items.length > 0) {
                    handlePlayTrack(result.items[0].track_id);
                  }
                }}
              >
                {playingTrackId !== null && !isAudioPaused ? <Square size={13} /> : <Play size={13} />}
                <span>
                  {playingTrackId !== null && !isAudioPaused ? "Detener secuencia" : "Escuchar secuencia"}
                </span>
              </button>

              <button
                type="button"
                className="tx-icon-btn"
                onClick={handleExportM3u8}
                disabled={isExporting}
              >
                <Download size={13} />
                <span>{isExporting ? "Exportando..." : "Exportar .m3u8"}</span>
              </button>
            </div>
          </div>

          <TransitionEvolutionChart items={result.items} />

          <div className="transition-steps-list">
            {result.items.map((item) => {
              const isPlayingThis = playingTrackId === item.track_id && !isAudioPaused;
              const roleLabel =
                item.role === "start" ? "A" : item.role === "end" ? "B" : String(item.position_index);

              return (
                <React.Fragment key={`${item.position_index}-${item.track_id}`}>
                  {item.step_from_prev && (
                    <div className="transition-connector">
                      <div className="transition-connector-line" />
                      <div className="transition-connector-pill">
                        <strong>{Math.round(item.step_from_prev.overall_coherence * 100)}% fluidez</strong>
                        <span>·</span>
                        <span>{item.step_from_prev.bridge_note}</span>
                        {item.step_from_prev.lyric_sim !== null && (
                          <>
                            <span>·</span>
                            <span>Lírica {Math.round(item.step_from_prev.lyric_sim * 100)}%</span>
                          </>
                        )}
                      </div>
                    </div>
                  )}

                  <div
                    className={`transition-step-row role-${item.role} ${
                      playingTrackId === item.track_id ? "is-playing" : ""
                    }`}
                  >
                    <div className="transition-step-index" title={`Progreso ${item.progress_pct}%`}>
                      {roleLabel}
                    </div>

                    <TrackArtwork
                      trackId={item.track_id}
                      size="sm"
                      pixelSize={44}
                      alt={item.title}
                      clickablePreview
                    />

                    <div className="transition-step-main">
                      <div className="transition-step-title-line">
                        <span className="transition-step-title">{item.title}</span>
                        <span className="transition-step-artist">— {item.artist}</span>
                        {item.album && (
                          <span className="transition-step-album">({item.album})</span>
                        )}
                      </div>

                      <div className="transition-badges-row">
                        {(item.genre || item.macro_genre) && (
                          <span className="tx-badge accent">{item.genre || item.macro_genre}</span>
                        )}
                        {item.bpm > 0 && <span className="tx-badge">{Math.round(item.bpm)} BPM</span>}
                        {item.camelot_code && (
                          <span className="tx-badge emerald">{item.camelot_code}</span>
                        )}
                        {item.macro_theme && (
                          <span className="tx-badge amber">{item.macro_theme}</span>
                        )}
                        <span className="tx-badge">{formatDuration(item.duration_sec)}</span>
                      </div>
                    </div>

                    <div className="transition-step-controls">
                      <button
                        type="button"
                        className="tx-icon-btn"
                        onClick={() => handlePlayTrack(item.track_id)}
                        title={isPlayingThis ? "Pausar" : "Escuchar esta canción"}
                      >
                        {isPlayingThis ? <Pause size={13} /> : <Play size={13} />}
                      </button>

                      {item.role === "bridge" && (
                        <button
                          type="button"
                          className="tx-icon-btn"
                          onClick={() => handleReplaceBridgeTrack(item.track_id)}
                          disabled={isComputing}
                          title="Descartar esta pista puente y buscar otra alternativa"
                        >
                          <RefreshCw size={13} />
                          <span>Cambiar</span>
                        </button>
                      )}
                    </div>
                  </div>
                </React.Fragment>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
};
