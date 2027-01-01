import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { apiClient } from "../api/client";
import { getUiPreferences, updateUiPreference } from "../utils/uiPreferences";

export interface PlayerQueueItem {
  queueKey: string;
  scope: "local" | "external";
  trackId?: number;
  artworkTrackId?: number | null;
  title: string;
  artist: string;
  album?: string;
  durationSec?: number;
  previewUrl?: string | null;
  coverUrl?: string | null;
  externalEntityType?: "artist" | "album" | "track";
  userRating?: number;
  externalLinks?: Record<string, string | undefined>;
}

export interface PlayerStateValue {
  queue: PlayerQueueItem[];
  queueIndex: number;
  activeItem: PlayerQueueItem | null;
  isPlaying: boolean;
  isBuffering: boolean;
  isResolvingPreview: boolean;
  volume: number;
  isMuted: boolean;
  playerNotice: string | null;
  playItem: (item: PlayerQueueItem, queueContext?: PlayerQueueItem[]) => void;
  playQueue: (items: PlayerQueueItem[], startIndex?: number) => void;
  enqueueItem: (item: PlayerQueueItem, playNext?: boolean) => void;
  playQueueIndex: (index: number) => void;
  removeQueueIndex: (index: number) => void;
  moveQueueItem: (fromIndex: number, toIndex: number) => void;
  clearQueue: () => void;
  togglePlay: () => void;
  playNext: () => void;
  playPrev: () => void;
  seekTo: (timeSec: number, autoPlay?: boolean) => void;
  setVolume: (vol: number) => void;
  toggleMute: () => void;
  stopAndClose: () => void;
  clearNotice: () => void;
}

export interface PlayerTimeValue {
  currentTimeSec: number;
  durationSec: number;
}

const PlayerStateContext = createContext<PlayerStateValue | null>(null);
const PlayerTimeContext = createContext<PlayerTimeValue>({
  currentTimeSec: 0,
  durationSec: 0,
});

export function usePlayerState(): PlayerStateValue {
  const ctx = useContext(PlayerStateContext);
  if (!ctx) {
    throw new Error("usePlayerState debe utilizarse dentro de <PlayerProvider>.");
  }
  return ctx;
}

export function usePlayerTime(): PlayerTimeValue {
  return useContext(PlayerTimeContext);
}

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON" || tag === "A") {
    return true;
  }
  if (target.isContentEditable) return true;
  const role = target.getAttribute("role");
  if (role === "button" || role === "option" || role === "slider" || role === "menuitem" || role === "tab") return true;
  if (target.closest('[role="dialog"][aria-modal="true"]')) return true;
  return Boolean(target.closest('[contenteditable="true"]'));
}

export const PlayerProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const [queue, setQueue] = useState<PlayerQueueItem[]>([]);
  const [queueIndex, setQueueIndex] = useState<number>(-1);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isBuffering, setIsBuffering] = useState<boolean>(false);
  const [isResolvingPreview, setIsResolvingPreview] = useState<boolean>(false);
  const [playerNotice, setPlayerNotice] = useState<string | null>(null);

  const [volume, setVolumeState] = useState<number>(() => {
    const saved = getUiPreferences().playerVolume;
    return Number.isFinite(saved) ? Math.max(0, Math.min(1, saved)) : 0.85;
  });
  const [isMuted, setIsMuted] = useState<boolean>(false);

  const [currentTimeSec, setCurrentTimeSec] = useState<number>(0);
  const [durationSec, setDurationSec] = useState<number>(0);

  const pendingSeekRef = useRef<number | null>(null);
  const shouldAutoPlayRef = useRef<boolean>(false);
  const retriedExpiredKeysRef = useRef<Set<string>>(new Set());
  const loadSeqRef = useRef<number>(0);
  const isSeekingRef = useRef<boolean>(false);

  const queueRef = useRef<PlayerQueueItem[]>(queue);
  queueRef.current = queue;
  const queueIndexRef = useRef<number>(queueIndex);
  queueIndexRef.current = queueIndex;
  const volumeRef = useRef<number>(volume);
  volumeRef.current = volume;
  const isMutedRef = useRef<boolean>(isMuted);
  isMutedRef.current = isMuted;
  const isPlayingRef = useRef<boolean>(isPlaying);
  isPlayingRef.current = isPlaying;

  const activeItem =
    queueIndex >= 0 && queueIndex < queue.length ? queue[queueIndex] : null;
  const activeItemRef = useRef<PlayerQueueItem | null>(activeItem);
  activeItemRef.current = activeItem;

  // Sincronizar volumen/mute con <audio>
  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.volume = isMuted ? 0 : volume;
      audioRef.current.muted = isMuted;
    }
    updateUiPreference("playerVolume", volume);
  }, [volume, isMuted]);

  // Pausar si AudioLabTab inicia su propio <audio>
  useEffect(() => {
    const onAuxPlay = () => {
      const el = audioRef.current;
      if (el && !el.paused) {
        shouldAutoPlayRef.current = false;
        el.pause();
        setIsPlaying(false);
      }
    };
    window.addEventListener("sonic-aux-audio-play", onAuxPlay);
    return () => {
      window.removeEventListener("sonic-aux-audio-play", onAuxPlay);
    };
  }, []);

  const notifyGlobalPlay = useCallback(() => {
    window.dispatchEvent(new CustomEvent("sonic-global-player-play"));
  }, []);

  const setVolume = useCallback((vol: number) => {
    const clamped = Math.max(0, Math.min(1, Number.isFinite(vol) ? vol : 0.85));
    setVolumeState(clamped);
    if (clamped > 0 && isMutedRef.current) {
      setIsMuted(false);
    } else if (clamped === 0 && !isMutedRef.current) {
      setIsMuted(true);
    }
  }, []);

  const toggleMute = useCallback(() => {
    setIsMuted((prev) => !prev);
  }, []);

  const resolvePreviewForItem = useCallback(
    async (item: PlayerQueueItem, forceRefresh: boolean = false) => {
      const entityType =
        item.externalEntityType ||
        (item.title ? "track" : item.album ? "album" : "artist");
      const res = await apiClient.resolveExternalPreview({
        entity_type: entityType,
        artist: item.artist,
        title: item.title,
        album: item.album,
        force_refresh: forceRefresh,
      });
      return res;
    },
    []
  );

  const activeQueueKey = activeItem?.queueKey ?? null;

  // Cargar fuente de audio cuando cambia la pista activa
  useEffect(() => {
    const el = audioRef.current;
    const item = activeItemRef.current;
    const seq = ++loadSeqRef.current;

    if (!el) return;
    if (!item) {
      el.pause();
      el.removeAttribute("src");
      el.load();
      setIsPlaying(false);
      setIsBuffering(false);
      setIsResolvingPreview(false);
      setCurrentTimeSec(0);
      setDurationSec(0);
      setPlayerNotice(null);
      pendingSeekRef.current = null;
      shouldAutoPlayRef.current = false;
      return;
    }

    let cancelled = false;
    setPlayerNotice(null);
    setCurrentTimeSec(pendingSeekRef.current ?? 0);
    setDurationSec(item.durationSec && item.durationSec > 0 ? item.durationSec : item.scope === "external" ? 30 : 0);
    setIsBuffering(true);
    shouldAutoPlayRef.current = true;

    const loadAndPlay = async () => {
      let streamUrl = "";
      if (item.scope === "local" && item.trackId) {
        streamUrl = apiClient.getTrackStreamUrl(item.trackId, false);
      } else if (item.previewUrl) {
        streamUrl = item.previewUrl;
      } else {
        setIsResolvingPreview(true);
        try {
          const res = await resolvePreviewForItem(item, false);
          if (cancelled || seq !== loadSeqRef.current) return;
          streamUrl = res.preview_url || "";
          if (res.cover_url || res.preview_url) {
            setQueue((prev) =>
              prev.map((q) =>
                q.queueKey === item.queueKey
                  ? {
                      ...q,
                      previewUrl: res.preview_url || q.previewUrl,
                      coverUrl: res.cover_url || q.coverUrl,
                      title: q.title || res.title || q.artist,
                    }
                  : q
              )
            );
          }
        } catch {
          streamUrl = "";
        } finally {
          if (!cancelled && seq === loadSeqRef.current) {
            setIsResolvingPreview(false);
          }
        }
      }

      if (cancelled || seq !== loadSeqRef.current) return;
      if (!streamUrl) {
        el.pause();
        el.removeAttribute("src");
        el.load();
        setIsPlaying(false);
        setIsBuffering(false);
        shouldAutoPlayRef.current = false;
        setPlayerNotice(
          item.scope === "local"
            ? "Archivo de audio local no disponible."
            : "Sin preview pública de 30s para este ítem. Usa los enlaces externos para escucharlo completo."
        );
        return;
      }

      notifyGlobalPlay();
      el.src = streamUrl;
      el.volume = isMutedRef.current ? 0 : volumeRef.current;
      el.muted = isMutedRef.current;
      el.load();
      try {
        await el.play();
        if (!cancelled && seq === loadSeqRef.current) {
          setIsPlaying(true);
        }
      } catch {
        // onCanPlay volverá a intentar si aún estaba cargando
        if (!cancelled && seq === loadSeqRef.current && el.paused) {
          setIsPlaying(false);
          setIsBuffering(false);
        }
      }
    };

    void loadAndPlay();

    return () => {
      cancelled = true;
    };
  }, [activeQueueKey, resolvePreviewForItem, notifyGlobalPlay]);

  const togglePlay = useCallback(() => {
    const el = audioRef.current;
    const item = activeItemRef.current;
    if (!el || !item) return;

    if (!el.paused) {
      shouldAutoPlayRef.current = false;
      el.pause();
      setIsPlaying(false);
    } else {
      if (!el.getAttribute("src")) {
        if (item.scope === "local" && item.trackId) {
          el.src = apiClient.getTrackStreamUrl(item.trackId, false);
        } else if (item.previewUrl) {
          el.src = item.previewUrl;
        }
        el.load();
      }
      notifyGlobalPlay();
      shouldAutoPlayRef.current = true;
      el.play()
        .then(() => setIsPlaying(true))
        .catch(() => {
          setIsPlaying(false);
        });
    }
  }, [notifyGlobalPlay]);

  const playNext = useCallback(() => {
    const q = queueRef.current;
    const idx = queueIndexRef.current;
    if (q.length === 0) return;
    if (idx + 1 < q.length) {
      pendingSeekRef.current = null;
      setQueueIndex(idx + 1);
    }
  }, []);

  const playPrev = useCallback(() => {
    const el = audioRef.current;
    const idx = queueIndexRef.current;
    if (el && el.currentTime > 3.5) {
      el.currentTime = 0;
      setCurrentTimeSec(0);
      return;
    }
    if (idx > 0) {
      pendingSeekRef.current = null;
      setQueueIndex(idx - 1);
    } else if (el) {
      el.currentTime = 0;
      setCurrentTimeSec(0);
    }
  }, []);

  const playQueue = useCallback(
    (items: PlayerQueueItem[], startIndex: number = 0) => {
      if (!items.length) return;
      const safeIdx = Math.max(0, Math.min(items.length - 1, startIndex));
      const target = items[safeIdx];
      pendingSeekRef.current = null;

      if (activeItemRef.current?.queueKey === target.queueKey) {
        setQueue(items);
        setQueueIndex(safeIdx);
        togglePlay();
        return;
      }

      retriedExpiredKeysRef.current.delete(target.queueKey);
      setQueue(items);
      setQueueIndex(safeIdx);
    },
    [togglePlay]
  );

  const playItem = useCallback(
    (item: PlayerQueueItem, queueContext?: PlayerQueueItem[]) => {
      const current = activeItemRef.current;
      if (current?.queueKey === item.queueKey) {
        togglePlay();
        return;
      }
      pendingSeekRef.current = null;
      retriedExpiredKeysRef.current.delete(item.queueKey);

      if (queueContext && queueContext.length > 0) {
        const idx = queueContext.findIndex((q) => q.queueKey === item.queueKey);
        if (idx >= 0) {
          setQueue(queueContext);
          setQueueIndex(idx);
          return;
        }
        setQueue([item, ...queueContext]);
        setQueueIndex(0);
        return;
      }

      const existingIdx = queueRef.current.findIndex((q) => q.queueKey === item.queueKey);
      if (existingIdx >= 0) {
        setQueueIndex(existingIdx);
        return;
      }

      setQueue([item]);
      setQueueIndex(0);
    },
    [togglePlay]
  );

  const enqueueItem = useCallback((item: PlayerQueueItem, playNextFlag: boolean = false) => {
    setQueue((prev) => {
      const existing = prev.findIndex((q) => q.queueKey === item.queueKey);
      if (existing >= 0) {
        if (!playNextFlag || existing === queueIndexRef.current || existing === queueIndexRef.current + 1) {
          return prev;
        }
        const copy = [...prev];
        const [moved] = copy.splice(existing, 1);
        const curIdx = queueIndexRef.current;
        const insertAt = Math.min(copy.length, existing < curIdx ? curIdx : curIdx + 1);
        copy.splice(insertAt, 0, moved);
        if (existing < curIdx) {
          setQueueIndex(Math.max(0, curIdx - 1));
        }
        return copy;
      }
      if (prev.length === 0) {
        setQueueIndex(0);
        return [item];
      }
      if (playNextFlag) {
        const insertAt = Math.min(prev.length, Math.max(0, queueIndexRef.current + 1));
        const copy = [...prev];
        copy.splice(insertAt, 0, item);
        return copy;
      }
      return [...prev, item];
    });
  }, []);

  const playQueueIndex = useCallback((index: number) => {
    const q = queueRef.current;
    if (index < 0 || index >= q.length) return;
    pendingSeekRef.current = null;
    if (index === queueIndexRef.current) {
      togglePlay();
      return;
    }
    setQueueIndex(index);
  }, [togglePlay]);

  const removeQueueIndex = useCallback((index: number) => {
    setQueue((prev) => {
      if (index < 0 || index >= prev.length) return prev;
      const next = prev.filter((_, i) => i !== index);
      setQueueIndex((cur) => {
        if (next.length === 0) return -1;
        if (index < cur) return cur - 1;
        if (index === cur) return Math.min(cur, next.length - 1);
        return cur;
      });
      return next;
    });
  }, []);

  const moveQueueItem = useCallback((fromIndex: number, toIndex: number) => {
    setQueue((prev) => {
      if (
        fromIndex < 0 ||
        toIndex < 0 ||
        fromIndex >= prev.length ||
        toIndex >= prev.length ||
        fromIndex === toIndex
      ) {
        return prev;
      }
      const next = [...prev];
      const [moved] = next.splice(fromIndex, 1);
      next.splice(toIndex, 0, moved);

      setQueueIndex((cur) => {
        if (cur === fromIndex) return toIndex;
        if (fromIndex < cur && toIndex >= cur) return cur - 1;
        if (fromIndex > cur && toIndex <= cur) return cur + 1;
        return cur;
      });
      return next;
    });
  }, []);

  const clearQueue = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.removeAttribute("src");
      audioRef.current.load();
    }
    shouldAutoPlayRef.current = false;
    pendingSeekRef.current = null;
    setIsPlaying(false);
    setIsBuffering(false);
    setQueue([]);
    setQueueIndex(-1);
    setCurrentTimeSec(0);
    setDurationSec(0);
    setPlayerNotice(null);
  }, []);

  const stopAndClose = clearQueue;

  const seekTo = useCallback(
    (timeSec: number, autoPlay: boolean = true) => {
      const el = audioRef.current;
      const item = activeItemRef.current;
      if (!el || !item) return;

      const totalDur =
        Number.isFinite(el.duration) && el.duration > 0
          ? el.duration
          : durationSec > 0
          ? durationSec
          : 0;
      const clamped =
        totalDur > 0
          ? Math.max(0, Math.min(Math.max(0, totalDur - 0.35), timeSec))
          : Math.max(0, timeSec);

      setCurrentTimeSec(clamped);
      isSeekingRef.current = true;
      setIsBuffering(true);

      if (autoPlay) {
        shouldAutoPlayRef.current = true;
        notifyGlobalPlay();
      }

      if (el.readyState >= 1) {
        try {
          el.currentTime = clamped;
        } catch {
          pendingSeekRef.current = clamped;
        }
      } else {
        pendingSeekRef.current = clamped;
      }

      if (autoPlay) {
        el.play()
          .then(() => setIsPlaying(true))
          .catch(() => {
            // Se reintentará en onCanPlay
          });
      }
    },
    [durationSec, notifyGlobalPlay]
  );

  const clearNotice = useCallback(() => setPlayerNotice(null), []);

  // Re-resolución automática de URL CDN firmada expirada en previews externos (1 reintento)
  const handleAudioError = useCallback(async () => {
    const item = activeItemRef.current;
    const el = audioRef.current;
    if (!item || !el) return;

    if (
      item.scope === "external" &&
      item.previewUrl &&
      !retriedExpiredKeysRef.current.has(item.queueKey)
    ) {
      retriedExpiredKeysRef.current.add(item.queueKey);
      setIsResolvingPreview(true);
      try {
        const res = await resolvePreviewForItem(item, true);
        if (activeItemRef.current?.queueKey !== item.queueKey) return;
        if (res.preview_url) {
          setQueue((prev) =>
            prev.map((q) =>
              q.queueKey === item.queueKey
                ? {
                    ...q,
                    previewUrl: res.preview_url || q.previewUrl,
                    coverUrl: res.cover_url || q.coverUrl,
                  }
                : q
            )
          );
          el.src = res.preview_url;
          el.load();
          el.play()
            .then(() => setIsPlaying(true))
            .catch(() => setIsPlaying(false));
          return;
        }
      } catch {
        // continuar al error normal
      } finally {
        setIsResolvingPreview(false);
      }
    }

    setIsPlaying(false);
    setIsBuffering(false);
    isSeekingRef.current = false;
    shouldAutoPlayRef.current = false;
    setPlayerNotice(
      item.scope === "local"
        ? "No se pudo reproducir el archivo de audio local."
        : "No se pudo cargar la preview de 30s (posible enlace expirado)."
    );
  }, [resolvePreviewForItem]);

  // Integración Media Session API (controles de teclado multimedia / pantalla de bloqueo móvil)
  useEffect(() => {
    if (typeof navigator === "undefined" || !("mediaSession" in navigator)) return;
    const ms = navigator.mediaSession;
    if (!activeItem) {
      ms.metadata = null;
      ms.playbackState = "none";
      return;
    }

    const artworkUrl =
      activeItem.scope === "local" && activeItem.trackId
        ? apiClient.getTrackArtworkUrl(activeItem.trackId, "md", false)
        : activeItem.artworkTrackId
        ? apiClient.getTrackArtworkUrl(activeItem.artworkTrackId, "md", false)
        : activeItem.coverUrl || "";

    const artwork = artworkUrl
      ? [{ src: artworkUrl, sizes: "320x320", type: "image/webp" }]
      : [];

    try {
      ms.metadata = new MediaMetadata({
        title: activeItem.title || "Sonic Anima",
        artist: activeItem.artist || "",
        album: activeItem.album || "Sonic Anima",
        artwork,
      });
    } catch {
      // ignorar si el navegador no soporta MediaMetadata
    }
    ms.playbackState = isPlaying ? "playing" : "paused";
  }, [activeItem, isPlaying]);

  useEffect(() => {
    if (typeof navigator === "undefined" || !("mediaSession" in navigator)) return;
    const ms = navigator.mediaSession;
    const safeSet = (action: MediaSessionAction, handler: MediaSessionActionHandler | null) => {
      try {
        ms.setActionHandler(action, handler);
      } catch {
        // acción no soportada
      }
    };
    safeSet("play", () => {
      if (!isPlayingRef.current) togglePlay();
    });
    safeSet("pause", () => {
      if (isPlayingRef.current) togglePlay();
    });
    safeSet("previoustrack", () => playPrev());
    safeSet("nexttrack", () => playNext());
    safeSet("seekto", (details) => {
      if (typeof details.seekTime === "number") {
        seekTo(details.seekTime, isPlayingRef.current);
      }
    });
    return () => {
      safeSet("play", null);
      safeSet("pause", null);
      safeSet("previoustrack", null);
      safeSet("nexttrack", null);
      safeSet("seekto", null);
    };
  }, [togglePlay, playPrev, playNext, seekTo]);

  // Atajo global Espacio = Play/Pause (cuando hay pista activa y no hay foco en inputs)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.ctrlKey || e.metaKey || e.altKey) return;
      if (queueRef.current.length === 0) return;
      if (isEditableElement(e.target)) return;
      e.preventDefault();
      togglePlay();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [togglePlay]);

  const stateValue = useMemo<PlayerStateValue>(
    () => ({
      queue,
      queueIndex,
      activeItem,
      isPlaying,
      isBuffering,
      isResolvingPreview,
      volume,
      isMuted,
      playerNotice,
      playItem,
      playQueue,
      enqueueItem,
      playQueueIndex,
      removeQueueIndex,
      moveQueueItem,
      clearQueue,
      togglePlay,
      playNext,
      playPrev,
      seekTo,
      setVolume,
      toggleMute,
      stopAndClose,
      clearNotice,
    }),
    [
      queue,
      queueIndex,
      activeItem,
      isPlaying,
      isBuffering,
      isResolvingPreview,
      volume,
      isMuted,
      playerNotice,
      playItem,
      playQueue,
      enqueueItem,
      playQueueIndex,
      removeQueueIndex,
      moveQueueItem,
      clearQueue,
      togglePlay,
      playNext,
      playPrev,
      seekTo,
      setVolume,
      toggleMute,
      stopAndClose,
      clearNotice,
    ]
  );

  const timeValue = useMemo<PlayerTimeValue>(
    () => ({
      currentTimeSec,
      durationSec,
    }),
    [currentTimeSec, durationSec]
  );

  return (
    <PlayerStateContext.Provider value={stateValue}>
      <PlayerTimeContext.Provider value={timeValue}>
        <audio
          ref={audioRef}
          preload="metadata"
          style={{ display: "none" }}
          onPlay={() => {
            setIsPlaying(true);
            notifyGlobalPlay();
          }}
          onPlaying={() => {
            setIsPlaying(true);
            setIsBuffering(false);
            isSeekingRef.current = false;
          }}
          onPause={() => {
            if (!isSeekingRef.current) {
              setIsPlaying(false);
              setIsBuffering(false);
            }
          }}
          onSeeking={() => {
            isSeekingRef.current = true;
            setIsBuffering(true);
          }}
          onSeeked={(e) => {
            isSeekingRef.current = false;
            setIsBuffering(false);
            setCurrentTimeSec(e.currentTarget.currentTime);
            if (shouldAutoPlayRef.current) {
              e.currentTarget.play().catch(() => {});
            }
          }}
          onWaiting={() => {
            setIsBuffering(true);
          }}
          onCanPlay={(e) => {
            setIsBuffering(false);
            if (pendingSeekRef.current !== null) {
              try {
                e.currentTarget.currentTime = pendingSeekRef.current;
                pendingSeekRef.current = null;
              } catch {
                // ignorar
              }
            }
            if (shouldAutoPlayRef.current && e.currentTarget.paused) {
              e.currentTarget.play().catch(() => {});
            }
          }}
          onLoadedMetadata={(e) => {
            const el = e.currentTarget;
            if (Number.isFinite(el.duration) && el.duration > 0) {
              setDurationSec(el.duration);
            }
            if (pendingSeekRef.current !== null) {
              try {
                el.currentTime = pendingSeekRef.current;
                pendingSeekRef.current = null;
              } catch {
                // ignorar
              }
            }
          }}
          onTimeUpdate={(e) => {
            if (!isSeekingRef.current) {
              setCurrentTimeSec(e.currentTarget.currentTime);
            }
          }}
          onEnded={() => {
            isSeekingRef.current = false;
            const q = queueRef.current;
            const idx = queueIndexRef.current;
            if (idx >= 0 && idx + 1 < q.length) {
              pendingSeekRef.current = null;
              setQueueIndex(idx + 1);
            } else {
              shouldAutoPlayRef.current = false;
              setIsPlaying(false);
              setIsBuffering(false);
              setCurrentTimeSec(0);
            }
          }}
          onError={() => {
            void handleAudioError();
          }}
        />
        {children}
      </PlayerTimeContext.Provider>
    </PlayerStateContext.Provider>
  );
};
