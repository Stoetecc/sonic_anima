import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Crosshair, Eye, EyeOff, Music, Search, Sparkles, X } from "lucide-react";
import { TrackSummaryNode } from "../../types";

export interface TrackSearchBarProps {
  nodes: TrackSummaryNode[];
  selectedTrackId: number | null;
  onSelectTrack: (node: TrackSummaryNode) => void;
  onLocateTrack: (trackId: number) => void;
  isFilterActive: boolean;
  onToggleFilter: () => void;
  hideNonMatches?: boolean;
  onToggleHideNonMatches?: () => void;
  onSearchFilterChange: (active: boolean, matchingIds: Set<number> | null) => void;
  inputRef?: React.RefObject<HTMLInputElement>;
}

function normalizeText(text: string): string {
  return text
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
}

/**
 * Resalta en negrita / acento las coincidencias del texto de búsqueda
 */
function highlightMatch(text: string, query: string) {
  if (!query.trim()) return text;
  const tokens = query.trim().split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return text;

  try {
    const escaped = tokens.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
    const regex = new RegExp(`(${escaped})`, "gi");
    const parts = text.split(regex);
    return (
      <>
        {parts.map((part, i) =>
          regex.test(part) ? (
            <mark key={i} className="search-match-mark">
              {part}
            </mark>
          ) : (
            part
          )
        )}
      </>
    );
  } catch {
    return text;
  }
}

export const TrackSearchBar: React.FC<TrackSearchBarProps> = ({
  nodes,
  selectedTrackId,
  onSelectTrack,
  onLocateTrack,
  isFilterActive,
  onToggleFilter,
  hideNonMatches = false,
  onToggleHideNonMatches,
  onSearchFilterChange,
  inputRef: externalInputRef,
}) => {
  const localInputRef = useRef<HTMLInputElement>(null);
  const inputRef = externalInputRef || localInputRef;
  const containerRef = useRef<HTMLDivElement>(null);
  const activeItemRef = useRef<HTMLDivElement>(null);

  const [query, setQuery] = useState<string>("");
  const [isOpen, setIsOpen] = useState<boolean>(false);
  const [activeIndex, setActiveIndex] = useState<number>(0);

  // Pre-normalizar texto de búsqueda de cada nodo (calculado 1 sola vez por dataset)
  const normalizedNodes = useMemo(() => {
    return nodes.map((node) => ({
      node,
      searchString: normalizeText(
        `${node.title} ${node.artist} ${node.album} ${node.genre} ${node.format} ${node.year ?? ""}`
      ),
    }));
  }, [nodes]);

  // Filtrado instantáneo (0-2 ms para 30.000 nodos)
  const tokens = useMemo(() => {
    return normalizeText(query.trim()).split(/\s+/).filter(Boolean);
  }, [query]);

  const matchingNodes = useMemo(() => {
    if (tokens.length === 0) return [];
    const results: TrackSummaryNode[] = [];
    for (let i = 0; i < normalizedNodes.length; i++) {
      const item = normalizedNodes[i];
      let matched = true;
      for (let t = 0; t < tokens.length; t++) {
        if (!item.searchString.includes(tokens[t])) {
          matched = false;
          break;
        }
      }
      if (matched) {
        results.push(item.node);
      }
    }
    return results;
  }, [tokens, normalizedNodes]);

  // Mantener actualizados los IDs filtrados en el canvas WebGL cuando el aislamiento 3D está encendido
  useEffect(() => {
    if (isFilterActive && matchingNodes.length > 0) {
      const idSet = new Set(matchingNodes.map((n) => n.id));
      onSearchFilterChange(true, idSet);
    } else if (isFilterActive && matchingNodes.length === 0) {
      onSearchFilterChange(false, null);
    } else {
      onSearchFilterChange(false, null);
    }
  }, [isFilterActive, matchingNodes, onSearchFilterChange]);

  // Si el usuario selecciona una pista externamente (clic en la nube), sincronizar activeIndex si coincide
  useEffect(() => {
    if (selectedTrackId !== null && matchingNodes.length > 0) {
      const idx = matchingNodes.findIndex((n) => n.id === selectedTrackId);
      if (idx >= 0) {
        setActiveIndex(idx);
      }
    }
  }, [selectedTrackId, matchingNodes]);

  // Auto-scroll del elemento activo en la lista desplegable
  useEffect(() => {
    if (activeItemRef.current) {
      activeItemRef.current.scrollIntoView({ block: "nearest" });
    }
  }, [activeIndex]);

  // Cierre al hacer clic fuera del componente
  useEffect(() => {
    const handleOutsideClick = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setIsOpen(false);
      }
    };
    document.addEventListener("mousedown", handleOutsideClick);
    return () => document.removeEventListener("mousedown", handleOutsideClick);
  }, []);

  // Atajos globales de teclado: Ctrl+K, Ctrl+F o barra inclinada '/'
  useEffect(() => {
    const handleGlobalKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isInput =
        target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable);

      if ((e.ctrlKey || e.metaKey) && (e.key === "k" || e.key === "f")) {
        e.preventDefault();
        inputRef.current?.focus();
        inputRef.current?.select();
        setIsOpen(true);
      } else if (e.key === "/" && !isInput) {
        e.preventDefault();
        inputRef.current?.focus();
        inputRef.current?.select();
        setIsOpen(true);
      }
    };

    window.addEventListener("keydown", handleGlobalKeyDown);
    return () => window.removeEventListener("keydown", handleGlobalKeyDown);
  }, [inputRef]);

  // Navegación secuencial de coincidencias (siguiente / anterior)
  const handleNext = useCallback(() => {
    if (matchingNodes.length === 0) return;
    const nextIdx = (activeIndex + 1) % matchingNodes.length;
    setActiveIndex(nextIdx);
    const target = matchingNodes[nextIdx];
    onLocateTrack(target.id);
    onSelectTrack(target);
  }, [activeIndex, matchingNodes, onLocateTrack, onSelectTrack]);

  const handlePrev = useCallback(() => {
    if (matchingNodes.length === 0) return;
    const prevIdx = (activeIndex - 1 + matchingNodes.length) % matchingNodes.length;
    setActiveIndex(prevIdx);
    const target = matchingNodes[prevIdx];
    onLocateTrack(target.id);
    onSelectTrack(target);
  }, [activeIndex, matchingNodes, onLocateTrack, onSelectTrack]);

  // Manejador de teclado en el input de búsqueda
  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (!isOpen) {
        setIsOpen(true);
      } else if (matchingNodes.length > 0) {
        setActiveIndex((prev) => (prev + 1) % matchingNodes.length);
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (!isOpen) {
        setIsOpen(true);
      } else if (matchingNodes.length > 0) {
        setActiveIndex((prev) => (prev - 1 + matchingNodes.length) % matchingNodes.length);
      }
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (matchingNodes.length > 0 && matchingNodes[activeIndex]) {
        const target = matchingNodes[activeIndex];
        onLocateTrack(target.id);
        onSelectTrack(target);
        setIsOpen(false);
      }
    } else if (e.key === "Escape") {
      setIsOpen(false);
      inputRef.current?.blur();
    }
  };

  const handleClear = () => {
    setQuery("");
    setActiveIndex(0);
    setIsOpen(false);
    if (isFilterActive) {
      onToggleFilter();
    }
    inputRef.current?.focus();
  };

  return (
    <div className="track-search-container" ref={containerRef}>
      <div className="track-search-bar-wrap">
        <div className="search-input-box">
          <Search size={14} className="search-input-icon" />
          <input
            ref={inputRef}
            type="text"
            className="search-text-input"
            placeholder={
              nodes.length === 0
                ? "Cargando biblioteca..."
                : `Buscar en ${nodes.length.toLocaleString("es-ES")} pistas... (Ctrl+K)`
            }
            value={query}
            disabled={nodes.length === 0}
            onChange={(e) => {
              setQuery(e.target.value);
              setActiveIndex(0);
              if (!isOpen && e.target.value.trim().length > 0) {
                setIsOpen(true);
              }
            }}
            onFocus={() => {
              if (query.trim().length > 0) {
                setIsOpen(true);
              }
            }}
            onKeyDown={handleKeyDown}
          />

          {query.length > 0 && (
            <button
              type="button"
              className="search-clear-btn"
              onClick={handleClear}
              title="Borrar búsqueda (Esc)"
            >
              <X size={13} />
            </button>
          )}

          {query.length === 0 && (
            <kbd className="search-kbd-hint" title="Presiona Ctrl+K para buscar en cualquier momento">
              Ctrl+K
            </kbd>
          )}
        </div>

        {/* Controles de navegación y aislamiento cuando hay búsqueda activa */}
        {tokens.length > 0 && (
          <div className="search-active-toolbar">
            <span className="search-count-tag" title="Canciones coincidentes">
              {matchingNodes.length > 0
                ? `${matchingNodes.length.toLocaleString("es-ES")} coincidencia${
                    matchingNodes.length === 1 ? "" : "s"
                  }`
                : "0 coincidencias"}
            </span>

            {matchingNodes.length > 1 && (
              <div className="search-nav-arrows">
                <button
                  type="button"
                  className="search-arrow-btn"
                  onClick={handlePrev}
                  title="Pista anterior coincidente"
                >
                  <ChevronLeft size={13} />
                </button>
                <span className="search-arrow-counter">
                  {activeIndex + 1}/{matchingNodes.length}
                </span>
                <button
                  type="button"
                  className="search-arrow-btn"
                  onClick={handleNext}
                  title="Pista siguiente coincidente"
                >
                  <ChevronRight size={13} />
                </button>
              </div>
            )}

            <button
              type="button"
              className={`search-isolate-toggle ${isFilterActive ? "active" : ""}`}
              onClick={onToggleFilter}
              title={
                isFilterActive
                  ? "Desactivar aislamiento (mostrar toda la galaxia)"
                  : "Aislar en 3D: enfocar únicamente las canciones de la búsqueda"
              }
            >
              <Sparkles size={13} />
              <span>{isFilterActive ? "Aislado 3D" : "Aislar 3D"}</span>
            </button>

            {isFilterActive && onToggleHideNonMatches && (
              <button
                type="button"
                className={`search-visibility-toggle ${hideNonMatches ? "active" : ""}`}
                onClick={onToggleHideNonMatches}
                title={
                  hideNonMatches
                    ? "Actualmente: Solo coincidencias visibles (fondo oculto). Clic para mostrar fondo atenuado"
                    : "Actualmente: Fondo atenuado en gris. Clic para ocultar totalmente el fondo y ver solo coincidencias"
                }
              >
                {hideNonMatches ? <EyeOff size={13} /> : <Eye size={13} />}
                <span>{hideNonMatches ? "Solo Coincidentes" : "Fondo Gris"}</span>
              </button>
            )}
          </div>
        )}
      </div>

      {/* Menú flotante con resultados enriquecidos */}
      {isOpen && tokens.length > 0 && (
        <div className="search-results-dropdown">
          <div className="dropdown-header">
            <div className="dropdown-title-wrap">
              <span className="dropdown-match-title">
                {matchingNodes.length === 0
                  ? "Sin resultados"
                  : `${matchingNodes.length.toLocaleString("es-ES")} pistas encontradas`}
              </span>
              {matchingNodes.length > 0 && (
                <span className="dropdown-query-tag">"{query}"</span>
              )}
            </div>

            {matchingNodes.length > 0 && (
              <div className="dropdown-header-actions">
                <button
                  type="button"
                  className={`dropdown-isolate-chip ${isFilterActive ? "active" : ""}`}
                  onClick={onToggleFilter}
                  title="Aislar clúster de búsqueda en la nube 2D/3D"
                >
                  <Sparkles size={12} />
                  <span>{isFilterActive ? "Aislado 3D" : "Aislar 3D"}</span>
                </button>
                {isFilterActive && onToggleHideNonMatches && (
                  <button
                    type="button"
                    className={`dropdown-visibility-chip ${hideNonMatches ? "active" : ""}`}
                    onClick={onToggleHideNonMatches}
                    title="Alternar entre atenuar el resto en gris u ocultarlo al 100%"
                  >
                    {hideNonMatches ? <EyeOff size={12} /> : <Eye size={12} />}
                    <span>{hideNonMatches ? "Ocultar fondo" : "Fondo gris"}</span>
                  </button>
                )}
              </div>
            )}
          </div>

          {matchingNodes.length === 0 ? (
            <div className="dropdown-empty-state">
              <p>
                No se encontró ninguna pista para <strong>"{query}"</strong>
              </p>
              <span>
                Prueba buscando por título, nombre del artista, álbum, género musical o extensión
                (ej. MP3, FLAC).
              </span>
            </div>
          ) : (
            <div className="dropdown-scroll-list">
              {matchingNodes.slice(0, 75).map((track, idx) => {
                const isSelected = selectedTrackId === track.id;
                const isActive = activeIndex === idx;

                return (
                  <div
                    key={track.id}
                    ref={isActive ? activeItemRef : null}
                    className={`dropdown-item-row ${isSelected ? "selected" : ""} ${
                      isActive ? "active" : ""
                    }`}
                    onClick={() => {
                      setActiveIndex(idx);
                      onLocateTrack(track.id);
                      onSelectTrack(track);
                      setIsOpen(false);
                    }}
                    onMouseEnter={() => setActiveIndex(idx)}
                  >
                    <div className="item-icon-col">
                      <Music size={14} className="track-icon" />
                    </div>

                    <div className="item-info-col">
                      <div className="item-title-line">
                        <span className="track-title-text">{highlightMatch(track.title, query)}</span>
                      </div>
                      <div className="item-sub-line">
                        <span className="track-artist-text">
                          {highlightMatch(track.artist, query)}
                        </span>
                        {track.album && (
                          <>
                            <span className="sub-bullet">·</span>
                            <span className="track-album-text">
                              {highlightMatch(track.album, query)}
                            </span>
                          </>
                        )}
                        {track.genre && (
                          <>
                            <span className="sub-bullet">·</span>
                            <span className="track-genre-text">{track.genre}</span>
                          </>
                        )}
                        {track.year && (
                          <>
                            <span className="sub-bullet">·</span>
                            <span className="track-year-text">{track.year}</span>
                          </>
                        )}
                      </div>
                    </div>

                    <div className="item-badges-col">
                      <span className="badge-fmt">{track.format}</span>
                      {track.metrics?.bpm && (
                        <span className="badge-bpm">{Math.round(track.metrics.bpm)} BPM</span>
                      )}
                      <button
                        type="button"
                        className="btn-locate-action"
                        title="Volar cámara hacia este punto en la galaxia"
                        onClick={(e) => {
                          e.stopPropagation();
                          setActiveIndex(idx);
                          onLocateTrack(track.id);
                          onSelectTrack(track);
                          setIsOpen(false);
                        }}
                      >
                        <Crosshair size={13} />
                        <span>Localizar</span>
                      </button>
                    </div>
                  </div>
                );
              })}

              {matchingNodes.length > 75 && (
                <div className="dropdown-overflow-notice">
                  Mostrando las primeras 75 de {matchingNodes.length.toLocaleString("es-ES")} pistas.
                  Escribe más letras para afinar la búsqueda.
                </div>
              )}
            </div>
          )}

          <div className="dropdown-footer">
            <div className="footer-keys">
              <span>
                <kbd>↑</kbd> <kbd>↓</kbd> Navegar
              </span>
              <span>
                <kbd>Enter</kbd> Localizar
              </span>
              <span>
                <kbd>Esc</kbd> Cerrar
              </span>
            </div>
            {matchingNodes.length > 0 && (
              <span className="footer-active-hint">
                Pista {activeIndex + 1} de {matchingNodes.length}
              </span>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
