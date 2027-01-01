import React from "react";
import { Activity, Database, Globe, Sparkles } from "lucide-react";
import { ArtworkPrecacheStatusResponse, PipelineStatusResponse } from "../../types";

interface LibraryHealthKpisProps {
  status: PipelineStatusResponse | null;
  artworkStatus?: ArtworkPrecacheStatusResponse | null;
}

export const LibraryHealthKpis: React.FC<LibraryHealthKpisProps> = ({
  status,
  artworkStatus = null,
}) => {
  const counts = status?.library_counts;
  const totalTracks = counts?.total_tracks ?? 0;
  const fastCount = counts?.fast_count ?? 0;
  const deepCount = counts?.deep_count ?? 0;
  const analyzedCount = fastCount + deepCount;
  const unanalyzedCount = counts?.unanalyzed_count ?? Math.max(0, totalTracks - analyzedCount);

  const acousticPct = totalTracks > 0 ? Math.round((analyzedCount / totalTracks) * 100) : 0;

  // Constelaciones y carátulas
  const phases = status?.phases;
  const constelPhase = phases?.constellations;
  const constelPct = Math.max(0, Math.min(100, Math.round(constelPhase?.progress_pct ?? 0)));

  const artSummary = artworkStatus?.summary;
  const artTotal = artSummary?.total_tracks ?? totalTracks;
  const artCached = artSummary?.cached_total ?? counts?.artwork_cached_total ?? 0;
  const artPct = artTotal > 0 ? Math.min(100, Math.round((artCached / artTotal) * 100)) : 0;

  // Formatos de audio
  const formats = counts?.audio_formats ?? {};
  const formatEntries = Object.entries(formats);

  return (
    <div className="pipeline-kpi-grid">
      {/* KPI 1: Biblioteca Total */}
      <div className="pipeline-kpi-card accent-cyan">
        <div className="kpi-icon-wrap icon-cyan">
          <Database size={20} />
        </div>
        <div className="kpi-content">
          <span className="kpi-label">Pistas en Biblioteca</span>
          <div className="kpi-value-row">
            <span className="kpi-main-val">{totalTracks.toLocaleString("es-ES")}</span>
            <span className="kpi-unit">archivos</span>
          </div>
          <div className="kpi-sub-row">
            {formatEntries.length > 0 ? (
              formatEntries.map(([fmt, count]) => (
                <span key={fmt} className="kpi-badge">
                  {fmt.toUpperCase()}: {count}
                </span>
              ))
            ) : (
              <span className="kpi-sub-text">FLAC, WAV, MP3 soportados</span>
            )}
          </div>
          <div className="ats-kpi-bar">
            <div
              className="ats-kpi-bar-fill"
              style={{
                width: `${totalTracks > 0 ? 100 : 0}%`,
                backgroundColor: "#38bdf8",
              }}
            />
          </div>
        </div>
      </div>

      {/* KPI 2: Análisis Acústico */}
      <div
        className={`pipeline-kpi-card ${
          acousticPct === 100 && totalTracks > 0 ? "accent-emerald" : "accent-blue"
        }`}
      >
        <div
          className={`kpi-icon-wrap ${
            acousticPct === 100 && totalTracks > 0 ? "icon-emerald" : "icon-blue"
          }`}
        >
          <Activity size={20} />
        </div>
        <div className="kpi-content">
          <span className="kpi-label">Extracción Acústica</span>
          <div className="kpi-value-row">
            <span className="kpi-main-val">{acousticPct}%</span>
            <span className="kpi-sub-counter">
              ({analyzedCount.toLocaleString("es-ES")} / {totalTracks.toLocaleString("es-ES")})
            </span>
          </div>
          <div className="kpi-sub-row">
            <span className="kpi-badge badge-deep">DEEP IA: {deepCount}</span>
            {fastCount > 0 && <span className="kpi-badge badge-fast">FAST: {fastCount}</span>}
            {unanalyzedCount > 0 && (
              <span className="kpi-badge badge-pending">{unanalyzedCount} pendientes</span>
            )}
          </div>
          <div className="ats-kpi-bar">
            <div
              className="ats-kpi-bar-fill"
              style={{
                width: `${acousticPct}%`,
                backgroundColor:
                  acousticPct === 100 && totalTracks > 0 ? "#10b981" : "#60a5fa",
              }}
            />
          </div>
        </div>
      </div>

      {/* KPI 3: Enriquecimiento Online */}
      <div className="pipeline-kpi-card accent-purple">
        <div className={`kpi-icon-wrap ${status?.has_lastfm_key ? "icon-purple" : "icon-amber"}`}>
          <Globe size={20} />
        </div>
        <div className="kpi-content">
          <span className="kpi-label">Metadatos & Géneros Online</span>
          <div className="kpi-value-row">
            <span className="kpi-main-val">MusicBrainz</span>
            <span className="kpi-unit">+ Last.fm</span>
          </div>
          <div className="kpi-sub-row">
            <span className={`kpi-badge ${status?.has_lastfm_key ? "badge-success" : "badge-warning"}`}>
              {status?.has_lastfm_key ? "Last.fm Conectado" : "Sin API Key de Last.fm"}
            </span>
            <span className="kpi-sub-text">Caché de álbumes activa</span>
          </div>
          <div className="ats-kpi-bar">
            <div
              className="ats-kpi-bar-fill"
              style={{
                width: `${status?.has_lastfm_key ? 100 : 50}%`,
                backgroundColor: "#a855f7",
              }}
            />
          </div>
        </div>
      </div>

      {/* KPI 4: Mapa 3D y Constelaciones */}
      <div className="pipeline-kpi-card accent-emerald">
        <div className={`kpi-icon-wrap ${constelPct === 100 ? "icon-emerald" : "icon-cyan"}`}>
          <Sparkles size={20} />
        </div>
        <div className="kpi-content">
          <span className="kpi-label">Mapa 3D & Constelaciones</span>
          <div className="kpi-value-row">
            <span className="kpi-main-val">{constelPct >= 100 ? "100% Lista" : `${constelPct}%`}</span>
            <span className="kpi-unit">en disco</span>
          </div>
          <div className="kpi-sub-row">
            <span className="kpi-badge badge-instant">
              {constelPct >= 100 ? "✓ Constelaciones calculadas" : "HDBSCAN + Cascos P85"}
            </span>
            {artTotal > 0 && (
              <span className="kpi-badge">Carátulas WebP: {artPct}%</span>
            )}
          </div>
          <div className="ats-kpi-bar">
            <div
              className="ats-kpi-bar-fill"
              style={{
                width: `${constelPct}%`,
                backgroundColor: "#10b981",
              }}
            />
          </div>
        </div>
      </div>
    </div>
  );
};
