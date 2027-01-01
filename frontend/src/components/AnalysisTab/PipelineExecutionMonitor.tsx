import React from "react";
import {
  Activity,
  AlertCircle,
  BookOpen,
  CheckCircle2,
  Loader2,
  Music,
  Pause,
  Play,
  RotateCw,
  Sparkles,
  Square,
  Zap,
} from "lucide-react";
import { PipelineStatusResponse } from "../../types";

interface PipelineExecutionMonitorProps {
  status: PipelineStatusResponse;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
  onGoToLyrics?: () => void;
  isDisconnected?: boolean;
  isServerBusy?: boolean;
  onRetryConnection?: () => void;
}

export const PipelineExecutionMonitor: React.FC<PipelineExecutionMonitorProps> = ({
  status,
  onPause,
  onResume,
  onStop,
  onGoToLyrics,
  isDisconnected = false,
  isServerBusy = false,
  onRetryConnection,
}) => {
  const isRunning = status.state === "RUNNING";
  const isPaused = status.state === "PAUSED";
  const isCompleted = status.state === "COMPLETED";
  const isStopping = status.state === "STOPPING";

  const overallPct = status.overall_progress_pct;
  const currentItem = status.current_item;
  const recentTracks = status.recent_tracks || [];

  const firstTrackKey = recentTracks[0]
    ? recentTracks[0].file_name || `${recentTracks[0].artist || ""}-${recentTracks[0].title || ""}`
    : null;

  const prevFirstTrackRef = React.useRef<string | null>(null);
  const [animatingKey, setAnimatingKey] = React.useState<string | null>(null);

  React.useEffect(() => {
    if (firstTrackKey && prevFirstTrackRef.current && prevFirstTrackRef.current !== firstTrackKey) {
      setAnimatingKey(firstTrackKey);
      const timer = setTimeout(() => {
        setAnimatingKey(null);
      }, 950);
      prevFirstTrackRef.current = firstTrackKey;
      return () => clearTimeout(timer);
    }
    prevFirstTrackRef.current = firstTrackKey;
  }, [firstTrackKey]);

  return (
    <div className="execution-monitor-card">
      <div className="monitor-top-bar">
        <div className="monitor-state-block">
          <div
            className={`monitor-state-pill ${
              isDisconnected
                ? "pill-disconnected"
                : isServerBusy
                ? "pill-busy"
                : isCompleted
                ? "pill-completed"
                : isPaused
                ? "pill-paused"
                : isRunning
                ? "pill-running"
                : "pill-idle"
            }`}
          >
            {isDisconnected && <AlertCircle size={14} />}
            {!isDisconnected && isServerBusy && <Loader2 size={14} className="animate-spin text-amber-400" />}
            {!isDisconnected && !isServerBusy && isRunning && <Loader2 size={14} className="animate-spin" />}
            {!isDisconnected && isPaused && <Pause size={14} />}
            {!isDisconnected && isCompleted && <CheckCircle2 size={14} />}
            <span>
              {isDisconnected
                ? (isRunning ? "SIN RESPUESTA (POSIBLE SATURACIÓN DE CPU)" : "SERVICIO DESCONECTADO")
                : isServerBusy && isRunning
                ? `CÁLCULO INTENSIVO: ${status.speed_label || "Procesando en CPU/GPU..."}`
                : isRunning
                ? `EJECUTANDO: ${status.speed_label || "Procesando..."}`
                : isPaused
                ? "PIPELINE EN PAUSA"
                : isStopping
                ? "DETENIENDO PIPELINE..."
                : isCompleted
                ? "PIPELINE 100% COMPLETADO · GALAXIA LISTA"
                : "EN ESPERA"}
            </span>
          </div>

          <span className="monitor-track-count-text">
            Pase general: {Math.round(overallPct)}% completado
          </span>
        </div>

        {/* Botonera de control unificada */}
        <div className="monitor-actions-row">
          {isDisconnected ? (
            <button
              type="button"
              className="btn-retry-connection"
              onClick={onRetryConnection}
            >
              <RotateCw size={14} />
              <span>Reintentar conexión</span>
            </button>
          ) : (
            <>
              {isRunning && (
                <button type="button" className="btn-monitor-ctrl btn-pause" onClick={onPause}>
                  <Pause size={16} />
                  <span>Pausar Todo</span>
                </button>
              )}

              {isPaused && (
                <button type="button" className="btn-monitor-ctrl btn-resume" onClick={onResume}>
                  <Play size={16} fill="currentColor" />
                  <span>Reanudar</span>
                </button>
              )}

              {(isRunning || isPaused) && (
                <button
                  type="button"
                  className="btn-monitor-ctrl btn-stop"
                  disabled={isStopping}
                  onClick={onStop}
                >
                  <Square size={16} fill="currentColor" />
                  <span>{isStopping ? "Deteniendo..." : "Detener"}</span>
                </button>
              )}

              {isCompleted && onGoToLyrics && status.include_lyrics_rag && (
                <button type="button" className="btn-monitor-ctrl btn-resume" onClick={onGoToLyrics}>
                  <BookOpen size={16} />
                  <span>Ir a Letras & RAG</span>
                </button>
              )}
            </>
          )}
        </div>
      </div>

      {/* Barra de progreso global con brillo neón */}
      <div className="monitor-overall-progress-track">
        <div
          className={`monitor-overall-progress-bar ${
            isDisconnected
              ? "bar-disconnected"
              : isCompleted
              ? "bar-completed"
              : isPaused
              ? "bar-paused"
              : "bar-active"
          }`}
          style={{ width: `${Math.min(100, Math.max(0, overallPct))}%` }}
        />
        {isRunning && !isDisconnected && <div className="bar-glare" />}
      </div>

      {/* Alerta contextual si se cayó el servicio */}
      {isDisconnected && (
        <div className="monitor-disconnected-alert" role="alert">
          <div className="alert-info-block">
            <AlertCircle size={20} className="text-red-400" />
            <div>
              <span className="alert-title">El servicio de fondo (backend) no responde</span>
              <span className="alert-desc">
                El servidor no ha respondido en los últimos sondeos. Si estabas en la fase de proyecciones o constelaciones, la CPU/GPU puede estar realizando un cálculo masivo (comprueba si el icono en la bandeja del sistema sigue en <strong>Servidor Activo</strong>). Los datos ya calculados están guardados de forma segura en SQLite WAL.
              </span>
            </div>
          </div>
          {onRetryConnection && (
            <button type="button" className="btn-retry-connection" onClick={onRetryConnection}>
              <RotateCw size={14} />
              <span>Reintentar</span>
            </button>
          )}
        </div>
      )}

      {/* Tarjeta de elemento actual en curso */}
      {currentItem && (isRunning || isPaused) && (
        <div
          key={`${currentItem.title}-${currentItem.artist || ""}`}
          className="current-item-banner"
        >
          <div className="item-icon-wrap">
            {currentItem.phase === "constellations" || currentItem.phase === "projections" ? (
              <Sparkles size={18} className="text-amber-400 animate-pulse" />
            ) : currentItem.phase === "lyrics_rag" ? (
              <BookOpen size={18} className="text-purple-400 animate-pulse" />
            ) : (
              <Music size={18} className="text-cyan animate-pulse" />
            )}
          </div>
          <div className="item-info-col">
            <div className="item-title-row">
              <span className="item-title-text">{currentItem.title}</span>
              {currentItem.artist && <span className="item-artist-text">· {currentItem.artist}</span>}
              {currentItem.format && <span className="item-fmt-badge">{currentItem.format.toUpperCase()}</span>}
              {isServerBusy && (
                <span className="stat-pill text-amber-400">
                  ⚡ Cálculo intensivo en curso...
                </span>
              )}
            </div>
            <div className="item-stats-row">
              {currentItem.bpm !== undefined && currentItem.bpm !== null && (
                <span className="stat-pill">BPM: {Math.round(currentItem.bpm)}</span>
              )}
              {currentItem.lufs !== undefined && currentItem.lufs !== null && (
                <span className="stat-pill">Sonoridad: {currentItem.lufs.toFixed(1)} LUFS</span>
              )}
              {currentItem.album && <span className="stat-pill">Álbum: {currentItem.album}</span>}
              {currentItem.cached_hits !== undefined && currentItem.cached_hits > 0 && (
                <span className="stat-pill text-emerald">Caché Álbum Hit ✓</span>
              )}
              {currentItem.detail && <span className="stat-pill text-cyan">{currentItem.detail}</span>}
            </div>
          </div>
        </div>
      )}

      {/* Ticker en vivo de últimas canciones procesadas */}
      {recentTracks.length > 0 && (
        <div className="monitor-recent-ticker">
          <span className="ticker-label">Últimas pistas registradas en SQLite WAL:</span>
          <div className="ticker-chips-scroll">
            {recentTracks.slice(0, 8).map((t, i) => {
              const chipKey = t.file_name || `${t.artist || "track"}-${t.title || i}-${t.bpm || ""}`;
              const isDropping = chipKey === animatingKey;
              return (
                <div
                  key={chipKey}
                  className={`ticker-chip ${isDropping ? "chip-dropping" : ""}`}
                >
                  <span className="chip-artist">{t.artist || "Desconocido"}</span>
                  <span className="chip-sep">-</span>
                  <span className="chip-title">{t.title || t.file_name}</span>
                  {t.bpm && <span className="chip-bpm">{Math.round(t.bpm)} BPM</span>}
                  {t.format && <span className="chip-fmt">{t.format.toUpperCase()}</span>}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Alerta crítica de GPU o error general */}
      {status.last_error && status.last_error.includes("CRITICAL_GPU_ERROR") ? (
        <div className="monitor-critical-gpu-alert">
          <div className="gpu-alert-header">
            <AlertCircle size={22} className="gpu-alert-icon animate-pulse" />
            <div className="gpu-alert-titles">
              <span className="gpu-alert-title">🚨 PARADA DE SEGURIDAD: FALLO CRÍTICO DE GPU (CUDA)</span>
              <span className="gpu-alert-subtitle">El pipeline se ha detenido de inmediato para evitar cálculos degradados en CPU</span>
            </div>
          </div>
          <p className="gpu-alert-desc">
            {status.last_error.replace("CRITICAL_GPU_ERROR: ", "")}
          </p>
          <div className="gpu-alert-recommendation">
            <span className="gpu-rec-badge">Acción requerida</span>
            <span>La memoria VRAM o el driver de NVIDIA han entrado en modo de protección. Guarda cualquier otro trabajo y <strong>reinicia el ordenador</strong> para restablecer la tarjeta gráfica antes de reanudar el análisis.</span>
          </div>
        </div>
      ) : status.last_error ? (
        <div className="monitor-error-alert">
          <AlertCircle size={16} className="text-red shrink-0" />
          <span>Advertencia / Error: {status.last_error}</span>
        </div>
      ) : null}
    </div>
  );
};
