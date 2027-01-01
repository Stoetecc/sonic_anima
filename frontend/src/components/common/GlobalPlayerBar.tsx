import React, { useEffect, useMemo, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  Download,
  ListMusic,
  Loader2,
  Music,
  Pause,
  Play,
  SkipBack,
  SkipForward,
  Trash2,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { apiClient } from "../../api/client";
import { usePlayerState, usePlayerTime } from "../../context/PlayerContext";
import { formatTimeSec } from "../../utils/time";
import { TrackArtwork } from "./TrackArtwork";
import "./GlobalPlayerBar.css";

const GlobalPlayerProgress: React.FC<{ onSeek: (t: number) => void; disabled: boolean }> = ({
  onSeek,
  disabled,
}) => {
  const { currentTimeSec, durationSec } = usePlayerTime();
  const safeDur = durationSec > 0 ? durationSec : 1;
  const pct = Math.max(0, Math.min(100, (currentTimeSec / safeDur) * 100));

  return (
    <>
      <div className="gp-mobile-progress-rail" aria-hidden="true">
        <div className="gp-mobile-progress-fill" style={{ width: `${pct}%` }} />
      </div>
      <div className="gp-progress-row">
        <span className="gp-time">{formatTimeSec(currentTimeSec)}</span>
        <input
          type="range"
          className="gp-seek-slider"
          min={0}
          max={safeDur}
          step={0.25}
          value={Math.min(currentTimeSec, safeDur)}
          disabled={disabled || durationSec <= 0}
          onChange={(e) => onSeek(Number(e.target.value))}
          aria-label="Posición de reproducción"
        />
        <span className="gp-time">{formatTimeSec(durationSec)}</span>
      </div>
    </>
  );
};

export const GlobalPlayerBar: React.FC = () => {
  const {
    queue,
    queueIndex,
    activeItem,
    isPlaying,
    isBuffering,
    isResolvingPreview,
    volume,
    isMuted,
    playerNotice,
    togglePlay,
    playNext,
    playPrev,
    seekTo,
    setVolume,
    toggleMute,
    stopAndClose,
    playQueueIndex,
    removeQueueIndex,
    moveQueueItem,
    clearQueue,
  } = usePlayerState();

  const [queueOpen, setQueueOpen] = useState(false);
  const [exportingM3u, setExportingM3u] = useState(false);

  useEffect(() => {
    if (queue.length === 0 && queueOpen) setQueueOpen(false);
  }, [queue.length, queueOpen]);

  const localTrackIds = useMemo(
    () =>
      queue
        .filter((q) => q.scope === "local" && typeof q.trackId === "number" && q.trackId > 0)
        .map((q) => q.trackId as number),
    [queue]
  );

  if (queue.length === 0 || !activeItem) {
    return null;
  }

  const handleExportQueueM3u = async () => {
    if (localTrackIds.length === 0 || exportingM3u) return;
    setExportingM3u(true);
    try {
      const blob = await apiClient.exportRecommendationsM3u(
        localTrackIds,
        "sonic_anima_cola"
      );
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "sonic_anima_cola.m3u8";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch {
      // ignorar fallo de descarga
    } finally {
      setExportingM3u(false);
    }
  };

  const thumbTrackId =
    activeItem.scope === "local" && activeItem.trackId
      ? activeItem.trackId
      : activeItem.artworkTrackId || null;

  return (
    <aside className="global-player-bar" aria-label="Reproductor global">
      {queueOpen && (
        <div className="gp-queue-popover" role="dialog" aria-label="Cola de reproducción">
          <div className="gp-queue-head">
            <div className="gp-queue-head-title">
              <ListMusic size={15} />
              <span>Cola de reproducción ({queue.length})</span>
            </div>
            <div className="gp-queue-head-actions">
              {localTrackIds.length > 0 && (
                <button
                  type="button"
                  className="gp-queue-action-btn"
                  onClick={handleExportQueueM3u}
                  disabled={exportingM3u}
                  title="Exportar pistas locales de la cola a .m3u8"
                >
                  <Download size={12} />
                  <span>{exportingM3u ? "..." : ".m3u8"}</span>
                </button>
              )}
              <button
                type="button"
                className="gp-queue-action-btn danger"
                onClick={() => {
                  setQueueOpen(false);
                  clearQueue();
                }}
                title="Vaciar cola"
              >
                <Trash2 size={12} />
                <span>Vaciar</span>
              </button>
              <button
                type="button"
                className="gp-icon-btn"
                onClick={() => setQueueOpen(false)}
                aria-label="Cerrar cola"
              >
                <X size={14} />
              </button>
            </div>
          </div>

          <div className="gp-queue-list">
            {queue.map((item, idx) => {
              const isCurrent = idx === queueIndex;
              return (
                <div
                  key={`${item.queueKey}-${idx}`}
                  className={`gp-queue-row ${isCurrent ? "is-active" : ""}`}
                >
                  <button
                    type="button"
                    className="gp-queue-row-main"
                    onClick={() => playQueueIndex(idx)}
                  >
                    <span className="gp-queue-idx">
                      {isCurrent && isPlaying ? "▶" : idx + 1}
                    </span>
                    <div className="gp-queue-meta">
                      <strong>{item.title}</strong>
                      <span>
                        {item.artist}
                        {item.scope === "external" ? " · Preview 30s" : ""}
                      </span>
                    </div>
                  </button>
                  <div className="gp-queue-row-controls">
                    <button
                      type="button"
                      className="gp-icon-btn xs"
                      disabled={idx === 0}
                      onClick={() => moveQueueItem(idx, idx - 1)}
                      title="Subir"
                      aria-label="Subir en la cola"
                    >
                      <ArrowUp size={12} />
                    </button>
                    <button
                      type="button"
                      className="gp-icon-btn xs"
                      disabled={idx === queue.length - 1}
                      onClick={() => moveQueueItem(idx, idx + 1)}
                      title="Bajar"
                      aria-label="Bajar en la cola"
                    >
                      <ArrowDown size={12} />
                    </button>
                    <button
                      type="button"
                      className="gp-icon-btn xs danger"
                      onClick={() => removeQueueIndex(idx)}
                      title="Quitar de la cola"
                      aria-label="Quitar de la cola"
                    >
                      <X size={12} />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      <GlobalPlayerProgress
        onSeek={(t) => seekTo(t, isPlaying)}
        disabled={isResolvingPreview}
      />

      <div className="gp-inner">
        <div className="gp-track-info">
          <div className="gp-artwork">
            {thumbTrackId ? (
              <TrackArtwork trackId={thumbTrackId} size="sm" pixelSize={42} />
            ) : activeItem.coverUrl ? (
              <img src={activeItem.coverUrl} alt={activeItem.title} />
            ) : (
              <Music size={18} />
            )}
          </div>
          <div className="gp-track-text">
            <div className="gp-title-line">
              <strong title={activeItem.title}>{activeItem.title}</strong>
              <span
                className={`gp-scope-badge ${
                  activeItem.scope === "local" ? "is-local" : "is-external"
                }`}
              >
                {activeItem.scope === "local" ? "Local" : "Preview 30s"}
              </span>
            </div>
            <span className="gp-artist-line" title={activeItem.artist}>
              {playerNotice ? (
                <span className="gp-notice-inline">{playerNotice}</span>
              ) : (
                <>
                  {activeItem.artist}
                  {activeItem.album ? ` · ${activeItem.album}` : ""}
                </>
              )}
            </span>
          </div>
        </div>

        <div className="gp-center">
          <div className="gp-transport">
            <button
              type="button"
              className="gp-icon-btn"
              onClick={playPrev}
              disabled={queueIndex <= 0 && !activeItem}
              title="Anterior"
              aria-label="Pista anterior"
            >
              <SkipBack size={16} />
            </button>

            <button
              type="button"
              className="gp-play-btn"
              onClick={togglePlay}
              title={isPlaying ? "Pausar (Espacio)" : "Reproducir (Espacio)"}
              aria-label={isPlaying ? "Pausar" : "Reproducir"}
            >
              {isBuffering || isResolvingPreview ? (
                <Loader2 size={17} className="animate-spin" />
              ) : isPlaying ? (
                <Pause size={17} />
              ) : (
                <Play size={17} />
              )}
            </button>

            <button
              type="button"
              className="gp-icon-btn"
              onClick={playNext}
              disabled={queueIndex + 1 >= queue.length}
              title="Siguiente"
              aria-label="Pista siguiente"
            >
              <SkipForward size={16} />
            </button>
          </div>
        </div>

        <div className="gp-right">
          <button
            type="button"
            className={`gp-queue-btn ${queueOpen ? "is-open" : ""}`}
            onClick={() => setQueueOpen((prev) => !prev)}
            title="Mostrar cola de reproducción"
            aria-expanded={queueOpen}
          >
            <ListMusic size={15} />
            <span>{queue.length}</span>
          </button>

          <div className="gp-volume-wrap">
            <button
              type="button"
              className="gp-icon-btn"
              onClick={toggleMute}
              title={isMuted || volume === 0 ? "Reactivar sonido" : "Silenciar"}
              aria-label={isMuted || volume === 0 ? "Reactivar sonido" : "Silenciar"}
            >
              {isMuted || volume === 0 ? <VolumeX size={15} /> : <Volume2 size={15} />}
            </button>
            <input
              type="range"
              className="gp-volume-slider"
              min={0}
              max={1}
              step={0.02}
              value={isMuted ? 0 : volume}
              onChange={(e) => setVolume(Number(e.target.value))}
              aria-label="Volumen global"
              title={`Volumen: ${Math.round((isMuted ? 0 : volume) * 100)}%`}
            />
          </div>

          <button
            type="button"
            className="gp-icon-btn danger"
            onClick={() => {
              setQueueOpen(false);
              stopAndClose();
            }}
            title="Detener y cerrar reproductor"
            aria-label="Cerrar reproductor global"
          >
            <X size={16} />
          </button>
        </div>
      </div>
    </aside>
  );
};
