import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  Check,
  ChevronDown,
  ChevronUp,
  Clock,
  Copy,
  Cpu,
  Disc3,
  Layers,
  Music,
  Play,
  RotateCcw,
  Search,
  Sliders,
  Sparkles,
  Trash2,
  Volume2,
  XCircle,
  Zap,
} from "lucide-react";
import { apiClient } from "../../api/client";
import { usePolling } from "../../hooks/usePolling";
import {
  AudioLabModelOption,
  AudioLabPresetType,
  AudioLabQueryResponse,
  AudioLabStatusResponse,
  TrackSearchResultItem,
} from "../../types";

const PRESETS: Array<{
  id: AudioLabPresetType;
  label: string;
  icon: React.ReactNode;
  hint: string;
}> = [
  {
    id: "instrumentation",
    label: "Instrumentación Detallada",
    icon: <Music size={15} />,
    hint: "Auditoría de instrumentos, voz/coros, roles en la mezcla y espacialidad estéreo.",
  },
  {
    id: "production_critique",
    label: "Crítica de Mezcla & Producción",
    icon: <Sliders size={15} />,
    hint: "Evaluación de masterización, balance tonal, compresión, dinámica e imagen estéreo.",
  },
];

export interface PersistentResultItem {
  id: string;
  timestamp: string;
  trackId: number;
  trackTitle: string;
  trackArtist: string;
  preset: AudioLabPresetType;
  presetLabel: string;
  modelUsed: string;
  executionTimeSec: number;
  analysisText: string;
  isSimulation?: boolean;
  isExpanded: boolean;
}

const STORAGE_KEY = "sonic_anima_audiolab_history_v1";

export const AudioLabTab: React.FC = () => {
  // Estado del modelo y telemetría de GPU
  const [modelStatus, setModelStatus] = useState<AudioLabStatusResponse | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>("qwen2_audio");
  const [precision, setPrecision] = useState<"float16" | "bfloat16">("float16");
  const [isLoadingModel, setIsLoadingModel] = useState<boolean>(false);
  const [allowSimulation, setAllowSimulation] = useState<boolean>(true);

  // Búsqueda y selección de pistas
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [searchResults, setSearchResults] = useState<TrackSearchResultItem[]>([]);
  const [isSearching, setIsSearching] = useState<boolean>(false);
  const [selectedTrack, setSelectedTrack] = useState<TrackSearchResultItem | null>(null);

  // Control del segmento de audio
  const [startSec, setStartSec] = useState<number>(0);
  const [durationSec, setDurationSec] = useState<number>(30);
  const [isPlayingAudio, setIsPlayingAudio] = useState<boolean>(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    const onGlobalPlay = () => {
      if (audioRef.current && !audioRef.current.paused) {
        audioRef.current.pause();
        setIsPlayingAudio(false);
      }
    };
    window.addEventListener("sonic-global-player-play", onGlobalPlay);
    return () => {
      window.removeEventListener("sonic-global-player-play", onGlobalPlay);
    };
  }, []);

  // Multi-selección de Presets para ejecución secuencial
  const [selectedPresets, setSelectedPresets] = useState<AudioLabPresetType[]>([
    "instrumentation",
    "production_critique",
  ]);
  const [customPrompt, setCustomPrompt] = useState<string>("");

  // Control de ejecución secuencial en lote
  const [isQuerying, setIsQuerying] = useState<boolean>(false);
  const [batchProgress, setBatchProgress] = useState<{
    current: number;
    total: number;
    currentLabel: string;
  } | null>(null);
  const abortBatchRef = useRef<boolean>(false);
  const [queryError, setQueryError] = useState<string | null>(null);

  // Historial Persistente en Pantalla
  const [resultsHistory, setResultsHistory] = useState<PersistentResultItem[]>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) return JSON.parse(saved);
    } catch {
      // Ignorar error de JSON corrupto
    }
    return [];
  });

  // Guardar en localStorage cuando cambie el historial
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(resultsHistory));
    } catch (e) {
      console.warn("No se pudo persistir historial en localStorage:", e);
    }
  }, [resultsHistory]);

  // Copia global
  const [copiedAll, setCopiedAll] = useState<boolean>(false);
  const [copiedCardId, setCopiedCardId] = useState<string | null>(null);

  // 1. Cargar estado inicial del modelo
  const refreshStatus = useCallback(async () => {
    try {
      const status = await apiClient.fetchAudioLabStatus();
      setModelStatus(status);
      if (status.status === "loaded") {
        setAllowSimulation(false);
      }
    } catch (err) {
      console.error("Error al obtener estado de Audio-LLM:", err);
    }
  }, []);

  usePolling(refreshStatus, 4000, true, { immediate: true });

  // 2. Cargar pistas iniciales
  useEffect(() => {
    const doInitialSearch = async () => {
      try {
        setIsSearching(true);
        const tracks = await apiClient.searchAudioLabTracks("", 20);
        setSearchResults(tracks);
        if (tracks.length > 0 && !selectedTrack) {
          setSelectedTrack(tracks[0]);
        }
      } catch (err) {
        console.error("Error al buscar pistas:", err);
      } finally {
        setIsSearching(false);
      }
    };
    doInitialSearch();
  }, []);

  // 3. Búsqueda con debounce
  useEffect(() => {
    const timer = setTimeout(async () => {
      try {
        setIsSearching(true);
        const tracks = await apiClient.searchAudioLabTracks(searchQuery, 25);
        setSearchResults(tracks);
      } catch (err) {
        console.error("Error al buscar pistas:", err);
      } finally {
        setIsSearching(false);
      }
    }, 250);
    return () => clearTimeout(timer);
  }, [searchQuery]);

  // Manejo de carga de modelo
  const handleLoadModel = async () => {
    try {
      setIsLoadingModel(true);
      await apiClient.loadAudioLabModel(selectedModel, precision);
      await refreshStatus();
    } catch (err: any) {
      alert(`Error al iniciar carga: ${err.message}`);
    } finally {
      setIsLoadingModel(false);
    }
  };

  // Manejo de descarga de modelo
  const handleUnloadModel = async () => {
    try {
      await apiClient.unloadAudioLabModel();
      await refreshStatus();
      setAllowSimulation(true);
    } catch (err: any) {
      alert(`Error al liberar VRAM: ${err.message}`);
    }
  };

  // Manejo de reproducción del fragmento
  const handleTogglePlay = () => {
    if (!audioRef.current || !selectedTrack) return;
    if (isPlayingAudio) {
      audioRef.current.pause();
      setIsPlayingAudio(false);
    } else {
      audioRef.current.currentTime = startSec;
      audioRef.current.play().catch((err) => console.warn("Audio playback error:", err));
      setIsPlayingAudio(true);
    }
  };

  // Detener audio al llegar al final del fragmento
  const handleTimeUpdate = () => {
    if (!audioRef.current) return;
    if (audioRef.current.currentTime >= startSec + durationSec) {
      audioRef.current.pause();
      setIsPlayingAudio(false);
    }
  };

  // Alternar selección de un preset en la lista
  const togglePresetSelection = (presetId: AudioLabPresetType) => {
    setSelectedPresets((prev) => {
      if (prev.includes(presetId)) {
        return prev.filter((p) => p !== presetId);
      } else {
        return [...prev, presetId];
      }
    });
  };

  // Cancelar lote en ejecución
  const handleCancelBatch = () => {
    abortBatchRef.current = true;
  };

  // Ejecución Secuencial (uno detrás de otro) con persistencia en pantalla
  const handleRunBatchQueries = async () => {
    if (!selectedTrack) {
      alert("Por favor, selecciona una pista antes de consultar al modelo.");
      return;
    }
    if (selectedPresets.length === 0) {
      alert("Selecciona al menos un modo de análisis para ejecutar.");
      return;
    }

    try {
      setIsQuerying(true);
      setQueryError(null);
      abortBatchRef.current = false;

      const total = selectedPresets.length;

      for (let i = 0; i < total; i++) {
        if (abortBatchRef.current) {
          console.warn("Ejecución en lote cancelada por el usuario.");
          break;
        }

        const presetId = selectedPresets[i];
        const presetDef = PRESETS.find((p) => p.id === presetId);
        const label = presetDef?.label || presetId;

        setBatchProgress({
          current: i + 1,
          total,
          currentLabel: label,
        });

        try {
          const res: AudioLabQueryResponse = await apiClient.queryAudioLab({
            track_id: selectedTrack.id,
            model_id: selectedModel,
            preset: presetId,
            custom_prompt: customPrompt.trim() ? customPrompt.trim() : null,
            start_sec: startSec,
            duration_sec: durationSec,
            allow_simulation: allowSimulation,
          });

          // Agregar el nuevo resultado al historial en pantalla
          const newItem: PersistentResultItem = {
            id: `res-${Date.now()}-${Math.random().toString(36).substring(2, 7)}`,
            timestamp: new Date().toLocaleTimeString(),
            trackId: selectedTrack.id,
            trackTitle: selectedTrack.title,
            trackArtist: selectedTrack.artist,
            preset: presetId,
            presetLabel: label,
            modelUsed: res.model_used,
            executionTimeSec: res.execution_time_sec,
            analysisText: res.analysis_text,
            isSimulation: res.is_simulation,
            isExpanded: true,
          };

          setResultsHistory((prev) => [newItem, ...prev]);
        } catch (itemErr: any) {
          console.error(`Error al ejecutar preset ${presetId}:`, itemErr);
          setQueryError(`Error en preset "${label}": ${itemErr.message}`);
          // Continuar con los siguientes si falla uno individual
        }
      }
    } catch (err: any) {
      console.error("Error general en el lote:", err);
      setQueryError(err.message || "Error al procesar el lote de consultas.");
    } finally {
      setIsQuerying(false);
      setBatchProgress(null);
      abortBatchRef.current = false;
    }
  };

  // Alternar colapsado/expandido de un resultado
  const toggleResultExpanded = (id: string) => {
    setResultsHistory((prev) =>
      prev.map((r) => (r.id === id ? { ...r, isExpanded: !r.isExpanded } : r))
    );
  };

  // Eliminar un resultado individual del historial
  const handleDeleteResult = (id: string) => {
    setResultsHistory((prev) => prev.filter((r) => r.id !== id));
  };

  // Limpiar toda la pantalla
  const handleClearAllResults = () => {
    if (resultsHistory.length === 0) return;
    if (confirm("¿Deseas limpiar todos los resultados de la pantalla?")) {
      setResultsHistory([]);
      localStorage.removeItem(STORAGE_KEY);
    }
  };

  // Copiar tarjeta individual
  const handleCopyCard = (item: PersistentResultItem) => {
    navigator.clipboard.writeText(item.analysisText);
    setCopiedCardId(item.id);
    setTimeout(() => setCopiedCardId(null), 2000);
  };

  // Copiar reporte completo consolidado en Markdown
  const handleCopyFullReport = () => {
    if (resultsHistory.length === 0) return;

    const sections = resultsHistory.map(
      (r, i) =>
        `# [${i + 1}/${resultsHistory.length}] ${r.presetLabel}: ${r.trackTitle} (${r.trackArtist})\n` +
        `> Modelo: ${r.modelUsed} · Tiempo: ${r.executionTimeSec}s · Hora: ${r.timestamp}\n\n` +
        `${r.analysisText}\n\n---\n`
    );

    const fullDossier =
      `# DOSSIER DE EVALUACIÓN ACÚSTICA MULTIMODAL\n` +
      `Generado en Sonic Anima - Laboratorio Acústico\n\n` +
      sections.join("\n");

    navigator.clipboard.writeText(fullDossier);
    setCopiedAll(true);
    setTimeout(() => setCopiedAll(false), 2000);
  };

  const isModelLoaded = modelStatus?.status === "loaded";
  const isModelLoading = modelStatus?.status === "loading" || isLoadingModel;
  const vramUsedGb = ((modelStatus?.vram_allocated_mb || 0) / 1024).toFixed(1);
  const vramTotalGb = ((modelStatus?.vram_total_mb || 0) / 1024).toFixed(1);
  const vramPct = modelStatus?.vram_total_mb
    ? Math.min(100, Math.round(((modelStatus.vram_allocated_mb || 0) / modelStatus.vram_total_mb) * 100))
    : 0;

  return (
    <div className="audio-lab-container is-embedded">
      {/* =================================================================== */}
      {/* BARRA SUPERIOR: TELEMETRÍA DE HARDWARE Y GESTIÓN DEL MODELO */}
      {/* =================================================================== */}
      <header className="audio-lab-header">
        <div className="al-model-selector-group">
          <div className="al-model-label">
            <Cpu size={16} className="text-accent" />
            <span>Modelo Fundacional:</span>
          </div>
          <select
            className="al-select"
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            disabled={isModelLoading || isQuerying}
          >
            {(modelStatus?.available_models || []).map((m: AudioLabModelOption) => (
              <option key={m.id} value={m.id}>
                {m.name} ({m.vram_estimate_gb} GB VRAM) {m.is_experimental ? "🧪" : ""}
              </option>
            ))}
          </select>

          <select
            className="al-select al-select-sm"
            value={precision}
            onChange={(e) => setPrecision(e.target.value as any)}
            disabled={isModelLoading || isModelLoaded || isQuerying}
          >
            <option value="float16">FP16 (Recomendado)</option>
            <option value="bfloat16">BF16 (Ampere/Ada)</option>
          </select>
        </div>

        {/* Telemetría VRAM GPU */}
        <div className="al-vram-group">
          <div className="al-vram-info">
            <span className="al-vram-title">
              {modelStatus?.device_name || "GPU CUDA"}:
            </span>
            <span className="al-vram-values">
              <strong>{vramUsedGb} GB</strong> / {vramTotalGb} GB ({vramPct}%)
            </span>
          </div>
          <div className="al-vram-bar-bg">
            <div
              className={`al-vram-bar-fill ${vramPct > 85 ? "vram-danger" : vramPct > 60 ? "vram-warning" : ""}`}
              style={{ width: `${vramPct}%` }}
            />
          </div>
        </div>

        {/* Acciones del Modelo */}
        <div className="al-actions-group">
          <div className="al-status-badge">
            <span
              className={`al-status-dot ${
                isModelLoaded
                  ? "dot-online"
                  : isModelLoading
                  ? "dot-loading"
                  : modelStatus?.status === "error"
                  ? "dot-error"
                  : "dot-offline"
              }`}
            />
            <span className="al-status-text">
              {isModelLoaded
                ? "En GPU"
                : isModelLoading
                ? "Cargando..."
                : modelStatus?.status === "error"
                ? "Error"
                : "En Reposo"}
            </span>
          </div>

          {!isModelLoaded ? (
            <button
              type="button"
              className="al-btn al-btn-primary"
              onClick={handleLoadModel}
              disabled={isModelLoading || isQuerying}
            >
              <Zap size={14} />
              <span>{isModelLoading ? "Cargando..." : "Cargar en GPU"}</span>
            </button>
          ) : (
            <button
              type="button"
              className="al-btn al-btn-secondary"
              onClick={handleUnloadModel}
              disabled={isQuerying}
            >
              <RotateCcw size={14} />
              <span>Liberar VRAM</span>
            </button>
          )}

          <label className="al-simulation-toggle" title="Permite probar la interfaz y evaluación inmediata sin descargar 15GB de pesos">
            <input
              type="checkbox"
              checked={allowSimulation}
              onChange={(e) => setAllowSimulation(e.target.checked)}
              disabled={isQuerying}
            />
            <span>Modo Simulación DSP</span>
          </label>
        </div>
      </header>

      {/* Mensaje de estado inferior del header */}
      {modelStatus?.status_message && (
        <div className="al-status-banner">
          <Activity size={13} />
          <span>{modelStatus.status_message}</span>
        </div>
      )}

      {/* =================================================================== */}
      {/* CUERPO PRINCIPAL: 2 COLUMNAS (SELECTOR / DECK + ESTUDIO IA) */}
      {/* =================================================================== */}
      <div className="audio-lab-body">
        {/* COLUMNA IZQUIERDA: Pistas y Reproductor de Audio */}
        <aside className="al-left-pane">
          <div className="al-search-box">
            <Search size={16} className="search-icon" />
            <input
              type="text"
              placeholder="Buscar canción, artista o álbum..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              disabled={isQuerying}
            />
            {searchQuery && (
              <button
                type="button"
                className="clear-search-btn"
                onClick={() => setSearchQuery("")}
              >
                ×
              </button>
            )}
          </div>

          {/* Lista de Pistas */}
          <div className="al-track-list">
            {isSearching && (
              <div className="al-searching-hint">
                <Activity size={14} className="spin" />
                <span>Buscando en SQLite...</span>
              </div>
            )}
            {!isSearching && searchResults.length === 0 && (
              <div className="al-empty-hint">No se encontraron pistas que coincidan.</div>
            )}
            {searchResults.map((t) => (
              <div
                key={t.id}
                className={`al-track-item ${selectedTrack?.id === t.id ? "active" : ""}`}
                onClick={() => {
                  if (isQuerying) return;
                  setSelectedTrack(t);
                  setStartSec(0);
                  setIsPlayingAudio(false);
                }}
              >
                <div className="track-disc-icon">
                  <Disc3 size={18} />
                </div>
                <div className="track-info-block">
                  <div className="track-title-row">
                    <span className="track-title">{t.title}</span>
                    <span className="track-fmt">{t.format}</span>
                  </div>
                  <div className="track-artist-row">
                    <span className="track-artist">{t.artist}</span>
                    <span className="track-duration">{Math.round(t.duration_sec)}s</span>
                  </div>
                </div>
              </div>
            ))}
          </div>

          {/* Cubierta y Deck de Audio de la Pista Seleccionada */}
          {selectedTrack && (
            <div className="al-audio-deck">
              <div className="deck-track-header">
                <div>
                  <h3 className="deck-title">{selectedTrack.title}</h3>
                  <p className="deck-artist">{selectedTrack.artist} · <em>{selectedTrack.album || "Álbum"}</em></p>
                </div>
                <span className="deck-genre-badge">{selectedTrack.genre}</span>
              </div>

              {/* Elemento de Audio Nativo oculto */}
              <audio
                ref={audioRef}
                src={`/api/audio/${selectedTrack.id}/stream`}
                onPlay={() => {
                  window.dispatchEvent(new CustomEvent("sonic-aux-audio-play"));
                }}
                onTimeUpdate={handleTimeUpdate}
                onEnded={() => setIsPlayingAudio(false)}
              />

              {/* Selector de Segmento para el Modelo */}
              <div className="deck-segment-controls">
                <div className="segment-label-row">
                  <span>Segmento a Interrogar:</span>
                  <strong>
                    {startSec}s - {Math.min(Math.round(selectedTrack.duration_sec), startSec + durationSec)}s ({durationSec}s)
                  </strong>
                </div>

                <input
                  type="range"
                  min={0}
                  max={Math.max(0, Math.round(selectedTrack.duration_sec) - durationSec)}
                  value={startSec}
                  disabled={isQuerying}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    setStartSec(val);
                    if (audioRef.current && isPlayingAudio) {
                      audioRef.current.currentTime = val;
                    }
                  }}
                  className="al-slider"
                />

                <div className="deck-duration-presets">
                  <span>Duración:</span>
                  {[15, 30, 45].map((d) => (
                    <button
                      key={d}
                      type="button"
                      disabled={isQuerying}
                      className={`dur-btn ${durationSec === d ? "active" : ""}`}
                      onClick={() => setDurationSec(d)}
                    >
                      {d}s
                    </button>
                  ))}
                  <button
                    type="button"
                    className={`deck-play-btn ${isPlayingAudio ? "playing" : ""}`}
                    onClick={handleTogglePlay}
                  >
                    {isPlayingAudio ? <Volume2 size={14} /> : <Play size={14} />}
                    <span>{isPlayingAudio ? "Pausar Clip" : "Escuchar Clip"}</span>
                  </button>
                </div>
              </div>
            </div>
          )}
        </aside>

        {/* COLUMNA DERECHA: Estudio de Análisis con IA */}
        <main className="al-right-pane">
          {/* =============================================================== */}
          {/* SELECCIÓN MÚLTIPLE DE PRESETS (DISEÑO REFINADO) */}
          {/* =============================================================== */}
          <div className="al-presets-header">
            <div className="presets-top-row">
              <div className="presets-title-block">
                <span className="presets-title">Modos de Análisis Acústico</span>
                <span className="presets-count-badge">
                  {selectedPresets.length} de {PRESETS.length} activos
                </span>
              </div>
            </div>

            {/* Grid Refinado de Presets (2 columnas) */}
            <div className="presets-grid">
              {PRESETS.map((p) => {
                const isSelected = selectedPresets.includes(p.id);
                const orderIndex = selectedPresets.indexOf(p.id);

                return (
                  <button
                    key={p.id}
                    type="button"
                    className={`al-preset-card ${isSelected ? "selected" : ""}`}
                    onClick={() => !isQuerying && togglePresetSelection(p.id)}
                    disabled={isQuerying}
                  >
                    <div className="al-preset-icon-box">
                      {p.icon}
                    </div>

                    <div className="al-preset-content">
                      <div className="al-preset-title-row">
                        <span className="al-preset-title">{p.label}</span>
                      </div>
                      <p className="al-preset-desc">{p.hint}</p>
                    </div>

                    <div className="al-preset-status">
                      {isSelected ? (
                        <div
                          className="al-step-indicator"
                          title={`Se ejecutará en el paso ${orderIndex + 1}`}
                        >
                          <span className="al-step-num">{orderIndex + 1}</span>
                          <Check size={10} className="al-step-check" />
                        </div>
                      ) : (
                        <div className="al-step-empty" title="Hacer clic para incluir en el análisis" />
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Caja de Prompt Adicional / Libre */}
          <div className="al-prompt-box">
            <div className="prompt-header-row">
              <span className="prompt-label">
                Instrucción adicional o prompt libre para los análisis seleccionados:
              </span>
              <span className="prompt-shortcut">Atajo: Ctrl + Enter</span>
            </div>

            <textarea
              className="al-textarea"
              rows={2}
              placeholder="Opcional: Añade contexto adicional que se inyectará a los prompts (ej. 'Presta especial atención a la calidez de la percusión y espacialidad de la guitarra')..."
              value={customPrompt}
              onChange={(e) => setCustomPrompt(e.target.value)}
              disabled={isQuerying}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                  handleRunBatchQueries();
                }
              }}
            />

            <div className="prompt-actions-row">
              <div className="query-meta-info">
                <span>Pista: <strong>{selectedTrack ? selectedTrack.title : "Ninguna"}</strong></span>
                <span>·</span>
                <span>Clip: <strong>{durationSec}s</strong></span>
                <span>·</span>
                <span>Prompts en serie: <strong>{selectedPresets.length}</strong></span>
                {allowSimulation && (
                  <span className="sim-indicator">⚡ Modo Rápido DSP</span>
                )}
              </div>

              <div className="execution-buttons-group">
                {isQuerying ? (
                  <button
                    type="button"
                    className="al-btn al-btn-danger"
                    onClick={handleCancelBatch}
                    title="Detener ejecución en lote tras el prompt actual"
                  >
                    <XCircle size={15} />
                    <span>Detener Lote</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    className="al-btn al-btn-primary al-btn-lg"
                    onClick={handleRunBatchQueries}
                    disabled={selectedPresets.length === 0 || !selectedTrack}
                  >
                    <Sparkles size={16} />
                    <span>
                      {selectedPresets.length === 0
                        ? "Selecciona al menos 1 prompt"
                        : selectedPresets.length === 1
                        ? "Ejecutar 1 Análisis"
                        : `Ejecutar ${selectedPresets.length} Análisis en Serie`}
                    </span>
                  </button>
                )}
              </div>
            </div>
          </div>

          {/* =============================================================== */}
          {/* BARRA DE PROGRESO DE EJECUCIÓN SECUENCIAL */}
          {/* =============================================================== */}
          {isQuerying && batchProgress && (
            <div className="al-batch-progress-card">
              <div className="batch-progress-header">
                <div className="batch-progress-title">
                  <Activity size={16} className="spin text-accent" />
                  <span>
                    Ejecutando {batchProgress.current} de {batchProgress.total}:{" "}
                    <strong>{batchProgress.currentLabel}</strong>
                  </span>
                </div>
                <span className="batch-progress-pct">
                  {Math.round((batchProgress.current / batchProgress.total) * 100)}%
                </span>
              </div>

              <div className="batch-progress-track">
                <div
                  className="batch-progress-fill"
                  style={{
                    width: `${(batchProgress.current / batchProgress.total) * 100}%`,
                  }}
                />
              </div>
              <span className="batch-progress-sub">
                Inferencia activa en {modelStatus?.device_name || "GPU"} · Los resultados van apareciendo abajo en tiempo real.
              </span>
            </div>
          )}

          {/* Mensaje de Error si hubo */}
          {queryError && (
            <div className="al-error-card">
              <AlertCircle size={18} />
              <div>
                <strong>Error en la Inferencia:</strong>
                <p>{queryError}</p>
              </div>
            </div>
          )}

          {/* =============================================================== */}
          {/* ÁREA DE RESULTADOS CON PERSISTENCIA EN PANTALLA */}
          {/* =============================================================== */}
          <div className="al-results-area">
            {/* Barra de Controles del Historial en Pantalla */}
            <div className="results-history-toolbar">
              <div className="results-count-group">
                <Layers size={16} className="text-accent" />
                <span className="results-count-title">
                  Resultados Persistentes en Pantalla: <strong>{resultsHistory.length}</strong>
                </span>
              </div>

              {resultsHistory.length > 0 && (
                <div className="history-actions-row">
                  {/* Botón para copiar reporte Markdown completo */}
                  <button
                    type="button"
                    className="history-action-btn"
                    onClick={handleCopyFullReport}
                    title="Copiar informe consolidado con todos los análisis completados"
                  >
                    {copiedAll ? <Check size={13} className="text-success" /> : <Copy size={13} />}
                    <span>{copiedAll ? "¡Dossier Copiado!" : "Copiar Reporte Completo"}</span>
                  </button>

                  {/* Limpiar pantalla */}
                  <button
                    type="button"
                    className="history-action-btn btn-danger-subtle"
                    onClick={handleClearAllResults}
                    title="Borrar todos los resultados de la pantalla"
                  >
                    <Trash2 size={13} />
                    <span>Limpiar Pantalla</span>
                  </button>
                </div>
              )}
            </div>

            {/* Estado Vacío */}
            {resultsHistory.length === 0 && !isQuerying && (
              <div className="al-empty-canvas">
                <Sparkles size={36} className="empty-icon" />
                <h3>Laboratorio Acústico Listo</h3>
                <p>
                  Selecciona uno o varios prompts predeterminados arriba y pulsa{" "}
                  <strong>"Ejecutar Análisis en Serie"</strong>. Cada resultado se irá acumulando y
                  persistiendo en pantalla de forma secuencial.
                </p>
              </div>
            )}

            {/* Lista Persistente de Resultados */}
            <div className="results-cards-stack">
              {resultsHistory.map((item, idx) => {
                const isCopied = copiedCardId === item.id;

                return (
                  <article key={item.id} className="al-response-card">
                    {/* Cabecera de la Tarjeta */}
                    <div className="res-card-header">
                      <div className="res-title-group">
                        <button
                          type="button"
                          className="res-card-expand-btn"
                          onClick={() => toggleResultExpanded(item.id)}
                          title={item.isExpanded ? "Colapsar tarjeta" : "Expandir tarjeta"}
                        >
                          {item.isExpanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                        </button>

                        <span className="res-card-index">#{resultsHistory.length - idx}</span>
                        <span className="res-badge-preset">{item.presetLabel}</span>
                        <span className="res-track-badge">
                          {item.trackTitle} · <em>{item.trackArtist}</em>
                        </span>
                        <span className="res-badge-model">{item.modelUsed}</span>
                        {item.isSimulation && (
                          <span className="res-badge-sim">Simulación Acústica DSP</span>
                        )}
                      </div>

                      <div className="res-actions-group">
                        <span className="res-time" title="Tiempo de inferencia">
                          <Clock size={12} />
                          {item.executionTimeSec}s
                        </span>
                        <span className="res-timestamp" title="Hora de ejecución">
                          {item.timestamp}
                        </span>

                        <button
                          type="button"
                          className="res-icon-btn"
                          onClick={() => handleCopyCard(item)}
                          title="Copiar texto de esta tarjeta"
                        >
                          {isCopied ? <Check size={13} className="text-success" /> : <Copy size={13} />}
                          <span>{isCopied ? "Copiado" : "Copiar"}</span>
                        </button>

                        <button
                          type="button"
                          className="res-icon-btn btn-trash"
                          onClick={() => handleDeleteResult(item.id)}
                          title="Eliminar este resultado de la pantalla"
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </div>

                    {/* Cuerpo de la Tarjeta (Visible si está expandida) */}
                    {item.isExpanded && (
                      <div className="res-card-body">
                        {/* Texto del Análisis */}
                        <div className="res-text-content">
                          <pre>{item.analysisText}</pre>
                        </div>
                      </div>
                    )}
                  </article>
                );
              })}
            </div>
          </div>
        </main>
      </div>
    </div>
  );
};
