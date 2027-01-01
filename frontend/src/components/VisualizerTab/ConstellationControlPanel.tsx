import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  ChevronRight,
  Crosshair,
  Eye,
  Hexagon,
  Layers,
  MousePointer,
  Music,
  Network,
  Palette,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Tag,
  X,
} from "lucide-react";
import {
  ConstellationClusterSummary,
  ConstellationResponse,
  TrackSummaryNode,
} from "../../types";

interface ConstellationControlPanelProps {
  isOpen: boolean;
  onClose: () => void;
  constellationsEnabled: boolean;
  onToggleEnabled: (enabled: boolean) => void;
  minClusterSize: number;
  onChangeMinClusterSize: (size: number) => void;
  assignNoise: boolean;
  onChangeAssignNoise: (assign: boolean) => void;
  colorByConstellation: boolean;
  onToggleColorByConstellation: () => void;
  showHulls: boolean;
  onToggleShowHulls: () => void;
  showMst: boolean;
  onToggleShowMst: () => void;
  showLabels: boolean;
  onToggleShowLabels: () => void;
  labelsHoverOnly?: boolean;
  onToggleLabelsHoverOnly?: (hoverOnly: boolean) => void;
  onHoverCluster?: (clusterId: number | null) => void;
  data: ConstellationResponse | null;
  loading: boolean;
  activeClusterId: number | null;
  onSelectCluster: (cluster: ConstellationClusterSummary | null) => void;
  onFlyToCluster: (cluster: ConstellationClusterSummary) => void;
  onRefresh: () => void;
  nodes?: TrackSummaryNode[];
  selectedTrackId?: number | null;
  onSelectTrack?: (node: TrackSummaryNode) => void;
  onLocateTrack?: (trackId: number) => void;
}

function formatDuration(sec?: number | null): string {
  if (sec == null || !Number.isFinite(sec) || sec <= 0) return "";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s < 10 ? "0" : ""}${s}`;
}

export const ConstellationControlPanel: React.FC<ConstellationControlPanelProps> = ({
  isOpen,
  onClose,
  constellationsEnabled,
  onToggleEnabled,
  minClusterSize,
  onChangeMinClusterSize,
  assignNoise,
  onChangeAssignNoise,
  colorByConstellation,
  onToggleColorByConstellation,
  showHulls,
  onToggleShowHulls,
  showMst,
  onToggleShowMst,
  showLabels,
  onToggleShowLabels,
  labelsHoverOnly = true,
  onToggleLabelsHoverOnly,
  onHoverCluster,
  data,
  loading,
  activeClusterId,
  onSelectCluster,
  onFlyToCluster,
  onRefresh,
  nodes = [],
  selectedTrackId = null,
  onSelectTrack,
  onLocateTrack,
}) => {
  const [localMinSize, setLocalMinSize] = useState<number>(minClusterSize);

  // Estados de navegación tipo Drill-Down (Nivel 1: Resumen de Constelaciones, Nivel 2: Pistas del Cúmulo)
  const [viewMode, setViewMode] = useState<"overview" | "tracks">("overview");
  const [selectedClusterForTracks, setSelectedClusterForTracks] =
    useState<ConstellationClusterSummary | null>(null);
  const [trackSearchQuery, setTrackSearchQuery] = useState<string>("");
  const [visibleTrackLimit, setVisibleTrackLimit] = useState<number>(150);
  const searchInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setLocalMinSize(minClusterSize);
  }, [minClusterSize]);

  // Sincronización automática tras 300ms si el usuario arrastra y suelta el ratón fuera del elemento
  useEffect(() => {
    if (localMinSize === minClusterSize) return;
    const t = setTimeout(() => {
      onChangeMinClusterSize(localMinSize);
    }, 300);
    return () => clearTimeout(t);
  }, [localMinSize, minClusterSize, onChangeMinClusterSize]);

  // Sincronización cuando cambia el cúmulo activo externamente o se recalculan las constelaciones
  useEffect(() => {
    if (activeClusterId === null) {
      setViewMode("overview");
      setSelectedClusterForTracks(null);
    } else if (data?.clusters) {
      const found = data.clusters.find((c) => c.cluster_id === activeClusterId);
      if (found) {
        setSelectedClusterForTracks(found);
      } else {
        setViewMode("overview");
        setSelectedClusterForTracks(null);
      }
    }
  }, [activeClusterId, data]);

  // Atajo de teclado: Escape vuelve al menú general de constelaciones
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && viewMode === "tracks") {
        setViewMode("overview");
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [viewMode]);

  // Extraer las pistas que pertenecen a la constelación activa
  const currentClusterTracks = useMemo(() => {
    if (!selectedClusterForTracks || !data?.node_cluster_ids || !nodes || nodes.length === 0) {
      return [];
    }
    const targetClusterId = selectedClusterForTracks.cluster_id;
    const nodeClusterIds = data.node_cluster_ids;
    if (nodeClusterIds.length !== nodes.length) {
      return [];
    }
    const result: TrackSummaryNode[] = [];
    for (let i = 0; i < nodes.length; i++) {
      if (nodeClusterIds[i] === targetClusterId) {
        result.push(nodes[i]);
      }
    }
    return result;
  }, [selectedClusterForTracks, data, nodes]);

  // Filtrado instantáneo por texto en el cliente
  const filteredClusterTracks = useMemo(() => {
    if (!trackSearchQuery.trim()) return currentClusterTracks;
    const q = trackSearchQuery.toLowerCase().trim();
    return currentClusterTracks.filter(
      (t) =>
        (t.title && t.title.toLowerCase().includes(q)) ||
        (t.artist && t.artist.toLowerCase().includes(q)) ||
        (t.album && t.album.toLowerCase().includes(q)) ||
        (t.genre && t.genre.toLowerCase().includes(q))
    );
  }, [currentClusterTracks, trackSearchQuery]);

  if (!isOpen) return null;

  const clusters = data?.clusters || [];
  const totalTracks = data?.total_tracks || 0;
  const clusteredTracks = data?.clustered_tracks || 0;
  const noiseTracks = data?.noise_tracks || 0;
  const coveragePct = totalTracks > 0 ? Math.round((clusteredTracks / totalTracks) * 100) : 0;

  const handleOpenCluster = (cluster: ConstellationClusterSummary) => {
    onSelectCluster(cluster);
    onFlyToCluster(cluster);
    setSelectedClusterForTracks(cluster);
    setTrackSearchQuery("");
    setVisibleTrackLimit(150);
    setViewMode("tracks");
  };

  const handleBackToOverview = () => {
    setViewMode("overview");
  };

  return (
    <div className="constellation-hud-panel">
      <div className="vts-accent-bar" />
      <div className={`constellation-slider-wrapper ${viewMode === "tracks" ? "slide-to-tracks" : ""}`}>
        {/* ===================================================================
            VISTA 1: MENÚ GENERAL DE CONSTELACIONES (HDBSCAN + 3D Visual)
            =================================================================== */}
        <div className="constellation-slide-view constellation-view-overview">
          {/* Cabecera */}
          <div className="constellation-panel-header">
            <div className="constellation-header-title">
              <Sparkles size={15} className="text-sky-400" />
              <span>Constelaciones Sonoras</span>
            </div>
            <div className="constellation-header-actions">
              <label className="constellation-master-toggle" title="Activar o desactivar las constelaciones en el mapa 3D">
                <input
                  type="checkbox"
                  checked={constellationsEnabled}
                  onChange={(e) => onToggleEnabled(e.target.checked)}
                />
                <span>{constellationsEnabled ? "Activo" : "Inactivo"}</span>
              </label>
              <button
                type="button"
                className="constellation-icon-btn"
                onClick={onRefresh}
                disabled={loading}
                title="Recalcular constelaciones"
              >
                <RefreshCw size={13} className={loading ? "spin" : ""} />
              </button>
              <button
                type="button"
                className="constellation-icon-btn"
                onClick={onClose}
                title="Ocultar panel de constelaciones"
              >
                <X size={14} />
              </button>
            </div>
          </div>

          {/* Controles de Granularidad y Capas (Motor HDBSCAN + 3D Visual fijo) */}
          <div className="constellation-controls-grid">
            <div className="constellation-slider-block">
              <div className="constellation-slider-top">
                <span>
                  Tamaño mín. cúmulo: <strong>{localMinSize} pistas</strong>
                </span>
                <label
                  className="constellation-noise-check"
                  title="Asignar el polvo estelar (pistas dispersas) a la constelación más cercana"
                >
                  <input
                    type="checkbox"
                    checked={assignNoise}
                    onChange={(e) => onChangeAssignNoise(e.target.checked)}
                  />
                  <span>
                    Absorber polvo
                    {!assignNoise && noiseTracks > 0 && (
                      <em style={{ fontStyle: "normal", opacity: 0.75, marginLeft: "0.2rem" }}>
                        ({noiseTracks > 999 ? `${(noiseTracks / 1000).toFixed(1)}k` : noiseTracks})
                      </em>
                    )}
                  </span>
                </label>
              </div>
              <input
                type="range"
                min={10}
                max={120}
                step={5}
                value={localMinSize}
                onChange={(e) => setLocalMinSize(Number(e.target.value))}
                onMouseUp={() => {
                  if (localMinSize !== minClusterSize) onChangeMinClusterSize(localMinSize);
                }}
                onTouchEnd={() => {
                  if (localMinSize !== minClusterSize) onChangeMinClusterSize(localMinSize);
                }}
                onKeyUp={() => {
                  if (localMinSize !== minClusterSize) onChangeMinClusterSize(localMinSize);
                }}
                className="constellation-range"
              />
              <div className="constellation-slider-sublabels">
                <span>10 pistas (Muchas constelaciones)</span>
                <span>120 pistas (Pocas)</span>
              </div>
            </div>

            {/* Toggles de Capas Visuales 3D */}
            <div className="constellation-layer-toggles">
              <button
                type="button"
                className={`constellation-layer-btn ${colorByConstellation ? "active" : ""}`}
                onClick={onToggleColorByConstellation}
                title="Colorear los nodos de la galaxia según su constelación"
              >
                <Palette size={12} />
                <span>Nodos</span>
              </button>
              <button
                type="button"
                className={`constellation-layer-btn ${showHulls ? "active" : ""}`}
                onClick={onToggleShowHulls}
                title="Mostrar cascos convexos 3D translúcidos podados al núcleo denso (P85)"
              >
                <Hexagon size={12} />
                <span>Cascos</span>
              </button>
              <button
                type="button"
                className={`constellation-layer-btn ${showMst ? "active" : ""}`}
                onClick={onToggleShowMst}
                title="Mostrar esqueleto de líneas estelares internas (Árbol Generador Mínimo / MST)"
              >
                <Network size={12} />
                <span>Líneas</span>
              </button>
              <button
                type="button"
                className={`constellation-layer-btn ${showLabels ? "active" : ""}`}
                onClick={onToggleShowLabels}
                title="Mostrar cartelería 3D flotante sobre el centroide de cada constelación"
              >
                <Tag size={12} />
                <span>Carteles</span>
              </button>
            </div>

            {/* Sub-toggle: Ocultar carteles y mostrarlos solo en hover con animación */}
            {showLabels && onToggleLabelsHoverOnly && (
              <div className="constellation-hover-subtoggle">
                <label
                  className="constellation-hover-check"
                  title="Ocultar las etiquetas y mostrarlas con animación suave solo al pasar el ratón sobre cada constelación"
                >
                  <input
                    type="checkbox"
                    checked={labelsHoverOnly}
                    onChange={(e) => onToggleLabelsHoverOnly(e.target.checked)}
                  />
                  <span>
                    <MousePointer size={11} className="inline-icon" /> Solo al apuntar (Hover animado)
                  </span>
                </label>
              </div>
            )}
          </div>

          {/* Barra de resumen estadístico */}
          <div className="constellation-summary-bar">
            <span>
              <Layers size={12} /> <strong>{clusters.length}</strong> constelaciones
            </span>
            <span>
              <strong>{clusteredTracks.toLocaleString("es-ES")}</strong> pistas ({coveragePct}%)
            </span>
            {noiseTracks > 0 && (
              <span title="Canciones en regiones de baja densidad no asignadas a ningún cúmulo">
                🌫️ {noiseTracks.toLocaleString("es-ES")} polvo
              </span>
            )}
          </div>

          {/* Botón rápido para limpiar aislamiento si hay una constelación filtrada */}
          {activeClusterId !== null && (
            <button
              type="button"
              className="constellation-clear-isolation-btn"
              onClick={() => onSelectCluster(null)}
              title="Quitar el aislamiento en el mapa 3D y mostrar todas las constelaciones"
            >
              <Eye size={13} />
              <span>Ver todas las constelaciones (Quitar aislamiento)</span>
            </button>
          )}

          {/* Lista interactiva de Constelaciones */}
          <div className="constellation-cluster-list">
            {loading ? (
              <div className="constellation-loading-state">
                <div className="projection-spinner" style={{ width: 22, height: 22 }} />
                <span>Detectando constelaciones y geometría 3D...</span>
              </div>
            ) : clusters.length === 0 ? (
              <div className="constellation-empty-state">
                No se detectaron cúmulos con estos parámetros. Prueba a reducir el tamaño mínimo del cúmulo.
              </div>
            ) : (
              clusters.map((c) => {
                const isSelected = activeClusterId === c.cluster_id;
                const topArtistNames = c.top_artists
                  .slice(0, 2)
                  .map((a) => a.artist)
                  .join(", ");
                const topGenreNames = c.top_genres
                  .slice(0, 2)
                  .map((g) => `${g.genre} (${g.pct}%)`)
                  .join(" · ");

                return (
                  <div
                    key={c.cluster_id}
                    className={`constellation-card ${isSelected ? "selected" : ""}`}
                    style={{
                      borderLeftColor: c.color,
                    }}
                    onMouseEnter={() => onHoverCluster?.(c.cluster_id)}
                    onMouseLeave={() => onHoverCluster?.(null)}
                    onClick={() => handleOpenCluster(c)}
                  >
                    <div className="constellation-card-top">
                      <div className="constellation-card-title-row">
                        <span
                          className="constellation-color-dot"
                          style={{ backgroundColor: c.color, boxShadow: `0 0 8px ${c.color}` }}
                        />
                        <span className="constellation-card-name" title={c.name}>
                          {c.short_label || c.name}
                        </span>
                      </div>
                      <div className="constellation-card-actions">
                        <span className="constellation-count-pill">
                          {c.track_count.toLocaleString("es-ES")} ({c.pct_of_library}%)
                        </span>
                        <button
                          type="button"
                          className="constellation-fly-btn"
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectCluster(c);
                            onFlyToCluster(c);
                          }}
                          title="Volar hacia esta constelación y enfocarla en 3D"
                        >
                          <Crosshair size={12} />
                        </button>
                        <ChevronRight size={13} className="constellation-card-arrow" />
                      </div>
                    </div>

                    <div className="constellation-card-meta">
                      {topGenreNames && (
                        <div className="constellation-meta-line">
                          <strong>Tags:</strong> {topGenreNames}
                        </div>
                      )}
                      {topArtistNames && (
                        <div className="constellation-meta-line">
                          <strong>Artistas:</strong> {topArtistNames}
                        </div>
                      )}
                      <div className="constellation-metrics-row">
                        <span>🥁 {c.metrics_summary.bpm_median} BPM</span>
                        <span>☀️ {(c.metrics_summary.centroid_mean / 1000).toFixed(1)} kHz</span>
                        <span>🔊 {c.metrics_summary.lufs_mean} LUFS</span>
                        {c.metrics_summary.harmonic_ratio_mean !== undefined && (
                          <span>🎼 {Math.round(c.metrics_summary.harmonic_ratio_mean * 100)}% H</span>
                        )}
                        {c.metrics_summary.percussive_ratio_mean !== undefined && (
                          <span>⚡ {Math.round(c.metrics_summary.percussive_ratio_mean * 100)}% P</span>
                        )}
                      </div>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* ===================================================================
            VISTA 2: LISTA DE PISTAS DE LA CONSTELACIÓN SELECCIONADA (DRILL-DOWN)
            =================================================================== */}
        <div className="constellation-slide-view constellation-view-tracks">
          {/* Cabecera con botón de Volver */}
          <div className="constellation-tracks-header">
            <button
              type="button"
              className="constellation-back-btn"
              onClick={handleBackToOverview}
              title="Volver al menú de constelaciones (Esc)"
            >
              <ArrowLeft size={13} />
              <span>Constelaciones</span>
            </button>

            <div className="constellation-tracks-header-title">
              {selectedClusterForTracks && (
                <span
                  className="constellation-color-dot"
                  style={{
                    backgroundColor: selectedClusterForTracks.color,
                    boxShadow: `0 0 8px ${selectedClusterForTracks.color}`,
                  }}
                />
              )}
              <span
                className="constellation-tracks-name"
                title={selectedClusterForTracks?.name || "Constelación"}
              >
                {selectedClusterForTracks?.short_label || selectedClusterForTracks?.name || "Constelación"}
              </span>
            </div>

            <div className="constellation-header-actions">
              {selectedClusterForTracks && (
                <button
                  type="button"
                  className="constellation-icon-btn"
                  onClick={() => onFlyToCluster(selectedClusterForTracks)}
                  title="Volar de nuevo al centro de esta constelación"
                >
                  <Crosshair size={13} />
                </button>
              )}
              <button
                type="button"
                className="constellation-icon-btn"
                onClick={onClose}
                title="Ocultar panel"
              >
                <X size={14} />
              </button>
            </div>
          </div>

          {/* Ficha de resumen y métricas de la constelación */}
          {selectedClusterForTracks && (
            <div className="constellation-tracks-info-strip">
              <div className="constellation-tracks-badge-row">
                <span className="constellation-badge-pill">
                  <Music size={11} /> {currentClusterTracks.length.toLocaleString("es-ES")} canciones
                </span>
                <span className="constellation-badge-pill">
                  🥁 {selectedClusterForTracks.metrics_summary.bpm_median} BPM
                </span>
                <span className="constellation-badge-pill">
                  🔊 {selectedClusterForTracks.metrics_summary.lufs_mean} LUFS
                </span>
                {selectedClusterForTracks.metrics_summary.harmonic_ratio_mean !== undefined && (
                  <span className="constellation-badge-pill">
                    🎼 {Math.round(selectedClusterForTracks.metrics_summary.harmonic_ratio_mean * 100)}% Armónico
                  </span>
                )}
                {selectedClusterForTracks.metrics_summary.percussive_ratio_mean !== undefined && (
                  <span className="constellation-badge-pill">
                    ⚡ {Math.round(selectedClusterForTracks.metrics_summary.percussive_ratio_mean * 100)}% Percusivo
                  </span>
                )}
                {selectedClusterForTracks.metrics_summary.tonal_strength_mean !== undefined && (
                  <span className="constellation-badge-pill">
                    🎹 {selectedClusterForTracks.metrics_summary.tonal_strength_mean.toFixed(2)}x Tonal
                  </span>
                )}
              </div>
              {selectedClusterForTracks.dominant_genre && (
                <div className="constellation-tracks-genre-row">
                  <span>Género dominante: <strong>{selectedClusterForTracks.dominant_genre}</strong></span>
                </div>
              )}
            </div>
          )}

          {/* Buscador y filtro interno de canciones */}
          <div className="constellation-tracks-search-box">
            <div className="constellation-search-input-wrap">
              <Search size={13} className="constellation-search-icon" />
              <input
                ref={searchInputRef}
                type="text"
                value={trackSearchQuery}
                onChange={(e) => {
                  setTrackSearchQuery(e.target.value);
                  setVisibleTrackLimit(150);
                }}
                placeholder="Filtrar por título, artista o álbum..."
                className="constellation-tracks-search-input"
              />
              {trackSearchQuery && (
                <button
                  type="button"
                  className="constellation-search-clear"
                  onClick={() => {
                    setTrackSearchQuery("");
                    searchInputRef.current?.focus();
                  }}
                  title="Borrar filtro de búsqueda"
                >
                  <X size={12} />
                </button>
              )}
            </div>
            {trackSearchQuery && (
              <div className="constellation-search-count">
                {filteredClusterTracks.length} de {currentClusterTracks.length} canciones encontradas
              </div>
            )}
          </div>

          {/* Lista scrolleable de canciones */}
          <div className="constellation-tracks-scroll-list">
            {filteredClusterTracks.length === 0 ? (
              <div className="constellation-empty-tracks">
                {trackSearchQuery ? (
                  <>
                    <Search size={22} className="empty-icon" />
                    <p>No se encontraron canciones que coincidan con "{trackSearchQuery}"</p>
                    <button
                      type="button"
                      className="constellation-reset-filter-btn"
                      onClick={() => setTrackSearchQuery("")}
                    >
                      Borrar filtro
                    </button>
                  </>
                ) : (
                  <p>No se encontraron canciones en esta constelación.</p>
                )}
              </div>
            ) : (
              <>
                {filteredClusterTracks.slice(0, visibleTrackLimit).map((track, idx) => {
                  const isSelected = selectedTrackId === track.id;
                  const bpm = track.metrics?.bpm ? Math.round(track.metrics.bpm) : null;
                  const durSec = track.metrics?.duration_sec;
                  const formattedDur = formatDuration(durSec);

                  return (
                    <div
                      key={track.id}
                      className={`constellation-track-item ${isSelected ? "selected" : ""}`}
                      onClick={() => {
                        onLocateTrack?.(track.id);
                        onSelectTrack?.(track);
                      }}
                      title={`Clic para localizar "${track.title}" en 3D e inspeccionar`}
                    >
                      <div className="constellation-track-idx">
                        {isSelected ? (
                          <Play size={11} className="constellation-track-playing-icon" />
                        ) : (
                          <span>{idx + 1}</span>
                        )}
                      </div>

                      <div className="constellation-track-details">
                        <span className="constellation-track-title" title={track.title || "Sin título"}>
                          {track.title || "Sin título"}
                        </span>
                        <span
                          className="constellation-track-sub"
                          title={`${track.artist || "Desconocido"}${track.album ? ` · ${track.album}` : ""}`}
                        >
                          {track.artist || "Desconocido"}
                          {track.album ? ` · ${track.album}` : ""}
                        </span>
                      </div>

                      <div className="constellation-track-meta">
                        {bpm && <span className="constellation-track-bpm">{bpm} bpm</span>}
                        {formattedDur && (
                          <span className="constellation-track-dur">{formattedDur}</span>
                        )}
                        <button
                          type="button"
                          className="constellation-track-fly"
                          onClick={(e) => {
                            e.stopPropagation();
                            onLocateTrack?.(track.id);
                            onSelectTrack?.(track);
                          }}
                          title="Enfocar en el mapa 3D"
                        >
                          <Crosshair size={11} />
                        </button>
                      </div>
                    </div>
                  );
                })}

                {filteredClusterTracks.length > visibleTrackLimit && (
                  <button
                    type="button"
                    className="constellation-load-more-btn"
                    onClick={() => setVisibleTrackLimit((prev) => prev + 150)}
                  >
                    Cargar más canciones (+{Math.min(150, filteredClusterTracks.length - visibleTrackLimit)} de{" "}
                    {filteredClusterTracks.length - visibleTrackLimit} restantes)
                  </button>
                )}
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
