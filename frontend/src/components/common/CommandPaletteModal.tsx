import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BookOpen,
  Compass,
  Disc3,
  FlaskConical,
  Keyboard,
  Loader2,
  Orbit,
  Pause,
  Play,
  Search,
  Settings,
  Sparkles,
  Trash2,
} from "lucide-react";
import { apiClient } from "../../api/client";
import { usePlayerState } from "../../context/PlayerContext";
import {
  CANONICAL_LYRIC_THEMES,
  LyricAlbumProfileItem,
  LyricsDatabaseTrackItem,
  SettingsSectionId,
} from "../../types";
import { CANONICAL_MACRO_GENRES } from "../../utils/macroGenres";
import "./CommandPalette.css";

type PaletteTab = "lyrics" | "discover" | "visualizer" | "experiments" | "analysis" | "settings";

interface CommandPaletteModalProps {
  open: boolean;
  onClose: () => void;
  onNavigateTab: (tab: PaletteTab) => void;
  onOpenSettings: (section?: SettingsSectionId) => void;
  onAskChatbot: (prompt: string) => void;
  onFocusTracksInVisualizer: (trackIds: number[], primaryTrackId?: number) => void;
  onOpenShortcuts: () => void;
}

interface PaletteItem {
  id: string;
  group: string;
  label: string;
  subtitle?: string;
  icon: React.ReactNode;
  run: () => void;
  secondaryActions?: Array<{
    label: string;
    onClick: () => void;
  }>;
}

export const CommandPaletteModal: React.FC<CommandPaletteModalProps> = ({
  open,
  onClose,
  onNavigateTab,
  onOpenSettings,
  onAskChatbot,
  onFocusTracksInVisualizer,
  onOpenShortcuts,
}) => {
  const { queue, isPlaying, playItem, togglePlay, clearQueue } = usePlayerState();
  const [query, setQuery] = useState("");
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [loadingRemote, setLoadingRemote] = useState(false);
  const [tracks, setTracks] = useState<LyricsDatabaseTrackItem[]>([]);
  const [albums, setAlbums] = useState<LyricAlbumProfileItem[]>([]);

  const inputRef = useRef<HTMLInputElement | null>(null);
  const dialogRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) {
      setQuery("");
      setTracks([]);
      setAlbums([]);
      setSelectedIdx(0);
      return;
    }
    window.setTimeout(() => inputRef.current?.focus(), 10);
  }, [open]);

  // Búsqueda remota debounceada sobre endpoints existentes (sin carga extra)
  useEffect(() => {
    if (!open) return;
    const trimmed = query.trim();
    if (trimmed.length < 2) {
      setTracks([]);
      setAlbums([]);
      setLoadingRemote(false);
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      setLoadingRemote(true);
      try {
        const [trRes, alRes] = await Promise.allSettled([
          apiClient.searchLyricsDatabase({ q: trimmed, limit: 10 }, { signal: controller.signal }),
          apiClient.getLyricAlbums({ q: trimmed, limit: 5 }, { signal: controller.signal }),
        ]);
        if (controller.signal.aborted) return;
        setTracks(trRes.status === "fulfilled" ? trRes.value.items || [] : []);
        setAlbums(alRes.status === "fulfilled" ? alRes.value.items || [] : []);
      } finally {
        if (!controller.signal.aborted) {
          setLoadingRemote(false);
        }
      }
    }, 180);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [open, query]);

  const items = useMemo<PaletteItem[]>(() => {
    const q = query.trim().toLowerCase();
    const list: PaletteItem[] = [];

    if (q.length >= 2) {
      list.push({
        id: "ask-chatbot",
        group: "Acciones IA",
        label: `Preguntar al Chatbot IA: «${query.trim()}»`,
        subtitle: "Abrir Lírica & Chatbot con esta consulta",
        icon: <Sparkles size={15} />,
        run: () => {
          onAskChatbot(query.trim());
          onClose();
        },
      });
    }

    for (const tr of tracks) {
      list.push({
        id: `track-${tr.id}`,
        group: "Canciones",
        label: tr.title,
        subtitle: `${tr.artist}${tr.album ? ` · ${tr.album}` : ""}`,
        icon: <Play size={14} />,
        run: () => {
          playItem({
            queueKey: `local-${tr.id}`,
            scope: "local",
            trackId: tr.id,
            artworkTrackId: tr.id,
            title: tr.title,
            artist: tr.artist,
            album: tr.album,
            durationSec: tr.duration_sec ?? undefined,
          });
          onClose();
        },
        secondaryActions: [
          {
            label: "Galaxia 3D",
            onClick: () => {
              onFocusTracksInVisualizer([tr.id], tr.id);
              onClose();
            },
          },
          {
            label: "Chatbot",
            onClick: () => {
              onAskChatbot(`Háblame de "${tr.title}" de ${tr.artist}: letra, emoción y sonido.`);
              onClose();
            },
          },
        ],
      });
    }

    for (const al of albums) {
      list.push({
        id: `album-${al.id}`,
        group: "Álbumes",
        label: al.album_name,
        subtitle: `${al.artist_name}${al.year ? ` (${al.year})` : ""} · ${al.track_count} pistas`,
        icon: <Disc3 size={14} />,
        run: () => {
          onAskChatbot(`Resume el concepto narrativo del álbum "${al.album_name}" de ${al.artist_name}.`);
          onClose();
        },
      });
    }

    const navActions: PaletteItem[] = [
      {
        id: "nav-lyrics",
        group: "Navegación",
        label: "Lírica, Temas & Chatbot IA",
        subtitle: "Atajo 1",
        icon: <BookOpen size={14} />,
        run: () => {
          onNavigateTab("lyrics");
          onClose();
        },
      },
      {
        id: "nav-discover",
        group: "Navegación",
        label: "Descubrimiento & Last.fm",
        subtitle: "Atajo 2",
        icon: <Compass size={14} />,
        run: () => {
          onNavigateTab("discover");
          onClose();
        },
      },
      {
        id: "nav-visualizer",
        group: "Navegación",
        label: "Constelaciones 3D",
        subtitle: "Atajo 3",
        icon: <Orbit size={14} />,
        run: () => {
          onNavigateTab("visualizer");
          onClose();
        },
      },
      {
        id: "nav-experiments",
        group: "Navegación",
        label: "Experimentos (Puente Sonoro / AudioLab)",
        subtitle: "Atajo 4",
        icon: <FlaskConical size={14} />,
        run: () => {
          onNavigateTab("experiments");
          onClose();
        },
      },
      {
        id: "nav-analysis",
        group: "Navegación",
        label: "Procesamiento & Pipeline Maestro",
        subtitle: "Atajo 5",
        icon: <Activity size={14} />,
        run: () => {
          onNavigateTab("analysis");
          onClose();
        },
      },
      {
        id: "nav-settings",
        group: "Navegación",
        label: "Opciones y Configuración",
        subtitle: "Atajo 6",
        icon: <Settings size={14} />,
        run: () => {
          onOpenSettings("all");
          onClose();
        },
      },
      {
        id: "open-shortcuts",
        group: "Acciones",
        label: "Ver hoja de atajos de teclado",
        subtitle: "Atajo ?",
        icon: <Keyboard size={14} />,
        run: () => {
          onClose();
          onOpenShortcuts();
        },
      },
    ];

    if (queue.length > 0) {
      navActions.unshift(
        {
          id: "player-toggle",
          group: "Reproductor",
          label: isPlaying ? "Pausar reproducción actual" : "Reanudar reproducción actual",
          subtitle: "Atajo Espacio",
          icon: isPlaying ? <Pause size={14} /> : <Play size={14} />,
          run: () => {
            togglePlay();
            onClose();
          },
        },
        {
          id: "player-clear",
          group: "Reproductor",
          label: "Vaciar cola de reproducción",
          subtitle: `${queue.length} pistas en cola`,
          icon: <Trash2 size={14} />,
          run: () => {
            clearQueue();
            onClose();
          },
        }
      );
    }

    const macroThemes: PaletteItem[] = CANONICAL_LYRIC_THEMES.map((th) => ({
      id: `theme-${th.id}`,
      group: "Macro-Temas Líricos",
      label: th.name,
      subtitle: "Explorar canciones de este tema con el Chatbot IA",
      icon: <Sparkles size={13} style={{ color: th.color_hex }} />,
      run: () => {
        onAskChatbot(`Muéstrame canciones destacadas del macro-tema "${th.name}".`);
        onClose();
      },
    }));

    const macroGenres: PaletteItem[] = CANONICAL_MACRO_GENRES.map((g) => ({
      id: `genre-${g.id}`,
      group: "Macro-Géneros",
      label: g.name,
      subtitle: "Consultar género en el Chatbot IA",
      icon: <Disc3 size={13} />,
      run: () => {
        onAskChatbot(`Recomiéndame pistas de mi biblioteca dentro del macro-género "${g.name}".`);
        onClose();
      },
    }));

    const matchesLocal = (it: PaletteItem) =>
      !q ||
      it.label.toLowerCase().includes(q) ||
      (it.subtitle || "").toLowerCase().includes(q);

    list.push(...navActions.filter(matchesLocal));
    if (q) {
      list.push(...macroThemes.filter(matchesLocal));
      list.push(...macroGenres.filter(matchesLocal));
    }
    return list;
  }, [
    query,
    tracks,
    albums,
    queue.length,
    isPlaying,
    playItem,
    togglePlay,
    clearQueue,
    onNavigateTab,
    onOpenSettings,
    onAskChatbot,
    onFocusTracksInVisualizer,
    onOpenShortcuts,
    onClose,
  ]);

  useEffect(() => {
    setSelectedIdx(0);
  }, [items.length]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setSelectedIdx((i) => (items.length ? (i + 1) % items.length : 0));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setSelectedIdx((i) => (items.length ? (i - 1 + items.length) % items.length : 0));
      } else if (e.key === "Enter" && items[selectedIdx]) {
        if (e.target instanceof HTMLElement && e.target.closest(".cp-mini-btn")) return;
        e.preventDefault();
        items[selectedIdx].run();
      } else if (e.key === "Tab" && dialogRef.current) {
        const focusables = dialogRef.current.querySelectorAll<HTMLElement>(
          'input, button:not([disabled]), [tabindex]:not([tabindex="-1"])'
        );
        if (focusables.length === 0) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, items, selectedIdx, onClose]);

  if (!open) return null;

  let lastGroup = "";
  return (
    <div className="cp-backdrop" onClick={onClose}>
      <div
        ref={dialogRef}
        className="cp-dialog"
        role="dialog"
        aria-modal="true"
        aria-label="Paleta de comandos global"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="cp-search-bar">
          {loadingRemote ? <Loader2 size={17} className="animate-spin" /> : <Search size={17} />}
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Buscar canciones, álbumes, temas, géneros o acciones..."
            aria-label="Buscar en paleta de comandos"
          />
          <span className="cp-kbd">Esc</span>
        </div>

        <div className="cp-results" role="listbox">
          {items.length === 0 ? (
            <div className="csd-empty">Sin coincidencias para «{query}».</div>
          ) : (
            items.map((item, idx) => {
              const showGroup = item.group !== lastGroup;
              lastGroup = item.group;
              return (
                <React.Fragment key={item.id}>
                  {showGroup && <div className="cp-group-label">{item.group}</div>}
                  <div
                    role="option"
                    aria-selected={idx === selectedIdx}
                    className={`cp-row ${idx === selectedIdx ? "is-selected" : ""}`}
                    onMouseEnter={() => setSelectedIdx(idx)}
                    onClick={item.run}
                  >
                    <span className="cp-row-icon">{item.icon}</span>
                    <div className="cp-row-text">
                      <strong>{item.label}</strong>
                      {item.subtitle && <span>{item.subtitle}</span>}
                    </div>
                    {item.secondaryActions && (
                      <div className="cp-row-actions">
                        {item.secondaryActions.map((act) => (
                          <button
                            key={act.label}
                            type="button"
                            className="cp-mini-btn"
                            onClick={(e) => {
                              e.stopPropagation();
                              act.onClick();
                            }}
                          >
                            {act.label}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                </React.Fragment>
              );
            })
          )}
        </div>

        <div className="cp-footer">
          <span>↑↓ Navegar · Enter Ejecutar · Esc Cerrar</span>
          <span>Ctrl+K Paleta · ? Atajos</span>
        </div>
      </div>
    </div>
  );
};
