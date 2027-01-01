import React, { useCallback, useEffect, useRef, useState } from "react";
import { Loader2, Pause, Play, RotateCcw, Volume2, VolumeX } from "lucide-react";
import { apiClient } from "../../api/client";
import { usePlayerState, usePlayerTime } from "../../context/PlayerContext";
import { AudioWaveformResponse } from "../../types";

interface TrackAudioPlayerProps {
  trackId: number;
  isDemo: boolean;
  title?: string;
  artist?: string;
  album?: string;
  fallbackDurationSec?: number;
  onTimeUpdateSec?: (currentTimeSec: number) => void;
  externalSeekRequest?: { timeSec: number; nonce: number } | null;
  autoPlayNonce?: number | null;
  onTrackEnded?: () => void;
  onPlayingChange?: (isPlaying: boolean) => void;
}

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const totalSec = Math.floor(seconds);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins}:${secs < 10 ? "0" : ""}${secs}`;
}

const DEFAULT_DISABLED_PEAKS = Array.from({ length: 72 }, () => 0.14);

export const TrackAudioPlayer: React.FC<TrackAudioPlayerProps> = ({
  trackId,
  isDemo,
  title,
  artist,
  album,
  fallbackDurationSec = 0,
  onTimeUpdateSec,
  externalSeekRequest = null,
  autoPlayNonce = null,
  onTrackEnded,
  onPlayingChange,
}) => {
  const {
    activeItem,
    isPlaying: globalIsPlaying,
    isBuffering: globalIsBuffering,
    volume,
    isMuted,
    playItem,
    togglePlay,
    seekTo,
    setVolume,
    toggleMute,
  } = usePlayerState();
  const { currentTimeSec: globalCurrentTime, durationSec: globalDuration } = usePlayerTime();

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const isScrubbingRef = useRef<boolean>(false);
  const scrubTimeRef = useRef<number>(0);
  const wasActivePlayingRef = useRef<boolean>(false);

  const [waveform, setWaveform] = useState<AudioWaveformResponse | null>(null);
  const [loadingWaveform, setLoadingWaveform] = useState<boolean>(true);
  const [scrubDisplayTime, setScrubDisplayTime] = useState<number | null>(null);
  const [hoverRatio, setHoverRatio] = useState<number | null>(null);
  const [canvasResizeTick, setCanvasResizeTick] = useState<number>(0);

  const isActiveGlobal =
    !isDemo && activeItem?.scope === "local" && activeItem?.trackId === trackId;

  const isPlaying = isActiveGlobal && globalIsPlaying;
  const isBuffering = isActiveGlobal && globalIsBuffering;
  const currentTime =
    scrubDisplayTime !== null ? scrubDisplayTime : isActiveGlobal ? globalCurrentTime : 0;

  const isDisabled = isDemo || (!loadingWaveform && (!waveform || !waveform.available));

  const effectiveDuration =
    isActiveGlobal && globalDuration > 0
      ? globalDuration
      : waveform?.duration_sec && waveform.duration_sec > 0
      ? waveform.duration_sec
      : fallbackDurationSec > 0
      ? fallbackDurationSec
      : 0;

  const buildQueueItem = useCallback(
    () => ({
      queueKey: `local-${trackId}`,
      scope: "local" as const,
      trackId,
      artworkTrackId: trackId,
      title: title?.trim() || `Pista #${trackId}`,
      artist: artist?.trim() || "",
      album: album?.trim() || undefined,
      durationSec: waveform?.duration_sec || fallbackDurationSec || 0,
    }),
    [trackId, title, artist, album, waveform?.duration_sec, fallbackDurationSec]
  );

  // Cargar picos de forma de onda y disponibilidad al cambiar de pista
  useEffect(() => {
    let cancelled = false;
    isScrubbingRef.current = false;
    setScrubDisplayTime(null);
    setHoverRatio(null);

    if (isDemo) {
      setWaveform({
        track_id: trackId,
        available: false,
        reason: "demo_mode",
        duration_sec: 0,
        format: "DEMO",
        points: 72,
        peaks: [],
      });
      setLoadingWaveform(false);
      return;
    }

    setWaveform(null);
    setLoadingWaveform(true);
    apiClient
      .fetchTrackWaveform(trackId, false, 96)
      .then((res) => {
        if (cancelled) return;
        setWaveform(res);
        setLoadingWaveform(false);
      })
      .catch(() => {
        if (cancelled) return;
        setWaveform({
          track_id: trackId,
          available: false,
          reason: "network_error",
          duration_sec: 0,
          format: "",
          points: 72,
          peaks: [],
        });
        setLoadingWaveform(false);
      });

    return () => {
      cancelled = true;
    };
  }, [trackId, isDemo]);

  // Redibujar la forma de onda al cambiar el ancho del contenedor
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === "undefined") return;
    let lastWidth = canvas.getBoundingClientRect().width;
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      const nextWidth = entry ? entry.contentRect.width : canvas.getBoundingClientRect().width;
      if (Math.abs(nextWidth - lastWidth) > 0.5) {
        lastWidth = nextWidth;
        setCanvasResizeTick((t) => t + 1);
      }
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  // Notificar al inspector el progreso de tiempo para karaoke .LRC sincronizado
  useEffect(() => {
    onTimeUpdateSec?.(currentTime);
  }, [currentTime, onTimeUpdateSec]);

  useEffect(() => {
    onPlayingChange?.(isPlaying);
    // Detectar fin natural de pista activa para callbacks de tracklist (p.ej. AlbumInspectorModal)
    if (
      wasActivePlayingRef.current &&
      !isPlaying &&
      isActiveGlobal &&
      globalCurrentTime === 0 &&
      onTrackEnded
    ) {
      onTrackEnded();
    }
    wasActivePlayingRef.current = isPlaying;
  }, [isPlaying, isActiveGlobal, globalCurrentTime, onPlayingChange, onTrackEnded]);

  const handleTogglePlay = () => {
    if (isDisabled) return;
    if (isActiveGlobal) {
      togglePlay();
    } else {
      playItem(buildQueueItem());
    }
  };

  const handleRestart = () => {
    if (isDisabled) return;
    if (isActiveGlobal) {
      seekTo(0, isPlaying);
    } else {
      playItem(buildQueueItem());
    }
  };

  const executeSeek = useCallback(
    (targetTime: number, autoPlay: boolean = true) => {
      if (isDisabled || effectiveDuration <= 0) return;
      const clamped = Math.max(0, Math.min(Math.max(0, effectiveDuration - 0.35), targetTime));
      if (!isActiveGlobal) {
        playItem(buildQueueItem());
        window.setTimeout(() => {
          seekTo(clamped, autoPlay);
        }, 60);
      } else {
        seekTo(clamped, autoPlay);
      }
    },
    [isDisabled, effectiveDuration, isActiveGlobal, playItem, buildQueueItem, seekTo]
  );

  // Permitir saltos externos desde líneas de letra .LRC
  const lastExternalNonceRef = useRef<number | null>(null);
  useEffect(() => {
    if (!externalSeekRequest) return;
    if (lastExternalNonceRef.current === externalSeekRequest.nonce) return;
    lastExternalNonceRef.current = externalSeekRequest.nonce;
    executeSeek(externalSeekRequest.timeSec, true);
  }, [externalSeekRequest, executeSeek]);

  // Permitir auto-reproducción al seleccionar pista en un tracklist de álbum
  const lastAutoPlayNonceRef = useRef<number | null>(autoPlayNonce);
  useEffect(() => {
    if (!autoPlayNonce || autoPlayNonce === lastAutoPlayNonceRef.current) return;
    lastAutoPlayNonceRef.current = autoPlayNonce;
    if (isDemo) return;
    if (!isActiveGlobal) {
      playItem(buildQueueItem());
    } else if (!globalIsPlaying) {
      togglePlay();
    }
  }, [autoPlayNonce, isDemo, isActiveGlobal, globalIsPlaying, playItem, buildQueueItem, togglePlay]);

  // Dibujo de la forma de onda interactiva en Canvas (alta densidad DPI)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(180, rect.width || 320);
    const height = Math.max(40, rect.height || 52);

    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const peaks =
      !isDisabled && waveform?.peaks && waveform.peaks.length > 0
        ? waveform.peaks
        : DEFAULT_DISABLED_PEAKS;

    const n = peaks.length;
    const gap = 1.6;
    const totalGap = gap * (n - 1);
    const barWidth = Math.max(1.5, (width - totalGap) / n);
    const progressRatio =
      !isDisabled && effectiveDuration > 0
        ? Math.max(0, Math.min(1, currentTime / effectiveDuration))
        : 0;

    const centerY = height / 2;
    const maxBarHeight = height - 8;

    for (let i = 0; i < n; i++) {
      const barRatio = (i + 0.5) / n;
      const amp = Math.max(0.08, Math.min(1, peaks[i] ?? 0.12));
      const h = Math.max(3, amp * maxBarHeight);
      const x = i * (barWidth + gap);
      const y = centerY - h / 2;

      if (isDisabled) {
        ctx.fillStyle = "rgba(100, 116, 139, 0.25)";
      } else if (barRatio <= progressRatio) {
        ctx.fillStyle = "#38bdf8";
      } else if (hoverRatio !== null && barRatio <= hoverRatio) {
        ctx.fillStyle = "rgba(56, 189, 248, 0.48)";
      } else {
        ctx.fillStyle = "rgba(148, 163, 184, 0.34)";
      }

      ctx.beginPath();
      ctx.roundRect(x, y, barWidth, h, Math.min(2, barWidth / 2));
      ctx.fill();
    }

    if (!isDisabled && (isPlaying || isBuffering || currentTime > 0) && effectiveDuration > 0) {
      const playheadX = Math.max(1, Math.min(width - 1, progressRatio * width));
      ctx.fillStyle = isBuffering ? "#38bdf8" : "#f8fafc";
      ctx.fillRect(playheadX - 0.75, 2, 1.5, height - 4);
    }

    if (!isDisabled && hoverRatio !== null) {
      const hoverX = Math.max(1, Math.min(width - 1, hoverRatio * width));
      ctx.fillStyle = "rgba(248, 250, 252, 0.45)";
      ctx.fillRect(hoverX - 0.5, 4, 1, height - 8);
    }

    ctx.restore();
  }, [
    waveform,
    isDisabled,
    currentTime,
    effectiveDuration,
    hoverRatio,
    isPlaying,
    isBuffering,
    canvasResizeTick,
  ]);

  const computeRatioFromPointer = (clientX: number): number => {
    const canvas = canvasRef.current;
    if (!canvas) return 0;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0) return 0;
    return Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (isDisabled) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    isScrubbingRef.current = true;
    const ratio = computeRatioFromPointer(e.clientX);
    const targetTime = ratio * effectiveDuration;
    scrubTimeRef.current = targetTime;
    setScrubDisplayTime(targetTime);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (isDisabled) return;
    const ratio = computeRatioFromPointer(e.clientX);
    setHoverRatio(ratio);
    if (isScrubbingRef.current) {
      const targetTime = ratio * effectiveDuration;
      scrubTimeRef.current = targetTime;
      setScrubDisplayTime(targetTime);
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (isScrubbingRef.current) {
      isScrubbingRef.current = false;
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        // ignore
      }
      const targetTime = scrubTimeRef.current;
      setScrubDisplayTime(null);
      executeSeek(targetTime, true);
    }
  };

  return (
    <div
      className={`inspector-audio-player ${isDisabled ? "player-disabled" : ""}`}
      aria-disabled={isDisabled}
    >
      <div className="player-controls-row">
        <div className="player-transport-left">
          <button
            type="button"
            className={`player-play-btn ${isPlaying ? "playing" : ""} ${isBuffering ? "buffering" : ""}`}
            onClick={handleTogglePlay}
            disabled={isDisabled}
            title={
              isDisabled
                ? "Reproductor desactivado (sin archivo local)"
                : isBuffering
                ? "Cargando audio..."
                : isPlaying
                ? "Pausar"
                : "Reproducir en el reproductor global"
            }
          >
            {isBuffering ? (
              <Loader2 size={15} className="player-spin-icon" />
            ) : isPlaying ? (
              <Pause size={15} />
            ) : (
              <Play size={15} />
            )}
          </button>

          <button
            type="button"
            className="player-icon-btn"
            onClick={handleRestart}
            disabled={isDisabled || currentTime <= 0}
            title="Volver al inicio"
          >
            <RotateCcw size={13} />
          </button>

          <div className="player-time-readout">
            <span className="time-current">
              {isDisabled ? "--:--" : formatTime(currentTime)}
            </span>
            <span className="time-sep">/</span>
            <span className="time-total">
              {isDisabled ? "--:--" : formatTime(effectiveDuration)}
            </span>
          </div>
        </div>

        <div className="player-volume-group">
          <button
            type="button"
            className="player-icon-btn"
            onClick={toggleMute}
            disabled={isDisabled}
            title={isMuted ? "Reactivar sonido" : "Silenciar"}
          >
            {isMuted || volume === 0 ? <VolumeX size={14} /> : <Volume2 size={14} />}
          </button>
          <input
            type="range"
            className="player-volume-slider"
            min={0}
            max={1}
            step={0.02}
            value={isMuted ? 0 : volume}
            disabled={isDisabled}
            onChange={(e) => setVolume(parseFloat(e.target.value))}
            title={`Volumen: ${Math.round((isMuted ? 0 : volume) * 100)}%`}
          />
        </div>
      </div>

      <div className="player-waveform-wrap">
        <canvas
          ref={canvasRef}
          className="player-waveform-canvas"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => {
            if (isScrubbingRef.current) {
              isScrubbingRef.current = false;
              setScrubDisplayTime(null);
            }
            setHoverRatio(null);
          }}
        />
        {!isDisabled && hoverRatio !== null && effectiveDuration > 0 && (
          <div
            className="player-hover-time"
            style={{ left: `${Math.min(92, Math.max(8, hoverRatio * 100))}%` }}
          >
            {formatTime(hoverRatio * effectiveDuration)}
          </div>
        )}
      </div>
    </div>
  );
};
