import React, { useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Database,
  ExternalLink,
  Globe,
  Key,
  Layers,
  Pause,
  Play,
  RefreshCw,
  RotateCw,
  ShieldAlert,
  Square,
  Tag,
  Zap,
} from "lucide-react";
import { apiClient } from "../../api/client";
import { usePolling } from "../../hooks/usePolling";
import {
  EnrichmentMode,
  EnrichmentProgressResponse,
  LastFmSettingsResponse,
} from "../../types";

export const EnrichmentPanel: React.FC = () => {
  const [status, setStatus] = useState<EnrichmentProgressResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Opciones de inicio
  const [mode, setMode] = useState<EnrichmentMode>("UNENRICHED_ONLY");
  const [maxTracks, setMaxTracks] = useState<string>("");

  // Configuración de Last.fm
  const [lastfmSettings, setLastfmSettings] = useState<LastFmSettingsResponse | null>(null);
  const [showLastfmInput, setShowLastfmInput] = useState(false);
  const [lastfmKeyInput, setLastfmKeyInput] = useState("");
  const [savingKey, setSavingKey] = useState(false);

  // Consultar configuración de Last.fm una sola vez al montar
  useEffect(() => {
    let cancelled = false;
    apiClient
      .fetchLastFmSetting()
      .then((res) => {
        if (!cancelled) setLastfmSettings(res);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  // Polling secuencial seguro del estado de enriquecimiento
  const failCountRef = React.useRef(0);
  const isEnrichRunning = status?.state === "RUNNING";
  usePolling(
    async () => {
      try {
        const data = await apiClient.fetchEnrichmentStatus();
        setStatus(data);
        failCountRef.current = 0;
      } catch {
        failCountRef.current += 1;
        if (failCountRef.current >= 2 && isEnrichRunning) {
          setErrorMsg("El servicio backend se ha detenido o ha crasheado inesperadamente.");
        }
      }
    },
    isEnrichRunning ? 1500 : 5000,
    true,
    { immediate: true }
  );

  const handleStart = async () => {
    try {
      setLoading(true);
      setErrorMsg(null);
      const limitVal = maxTracks ? parseInt(maxTracks, 10) : null;
      const res = await apiClient.startEnrichment({
        mode,
        max_tracks: limitVal && limitVal > 0 ? limitVal : null,
        override_genre: false,
        override_year: false,
      });
      setStatus(res);
    } catch (err: any) {
      setErrorMsg(err.message || "Error al iniciar el enriquecimiento.");
    } finally {
      setLoading(false);
    }
  };

  const handlePause = async () => {
    try {
      const res = await apiClient.pauseEnrichment();
      setStatus(res);
    } catch (err: any) {
      setErrorMsg(err.message);
    }
  };

  const handleResume = async () => {
    try {
      const res = await apiClient.resumeEnrichment();
      setStatus(res);
    } catch (err: any) {
      setErrorMsg(err.message);
    }
  };

  const handleStop = async () => {
    try {
      const res = await apiClient.stopEnrichment();
      setStatus(res);
    } catch (err: any) {
      setErrorMsg(err.message);
    }
  };

  const handleSaveLastFmKey = async () => {
    try {
      setSavingKey(true);
      const res = await apiClient.updateLastFmSetting(lastfmKeyInput);
      setLastfmSettings(res);
      setShowLastfmInput(false);
      setLastfmKeyInput("");
    } catch (err: any) {
      setErrorMsg(err.message || "Error guardando la clave de Last.fm.");
    } finally {
      setSavingKey(false);
    }
  };

  const isRunning = status?.state === "RUNNING";
  const isPaused = status?.state === "PAUSED";
  const total = status?.total_candidates || 0;
  const processed = status?.processed_tracks || 0;
  const progressPct = total > 0 ? Math.min(100, Math.round((processed / total) * 100)) : 0;
  const lib = status?.library_summary;

  return (
    <div className="panel-card enrichment-panel-card">
      <div className="enrichment-header">
        <div className="enrichment-title-block">
          <h3>
            <Globe size={20} className="accent-icon" /> Enriquecimiento Online de Metadatos y Géneros (TASK-002)
          </h3>
          <p className="section-caption">
            Conexión asíncrona desacoplada con <strong>MusicBrainz API</strong> (1 req/s) y <strong>Last.fm</strong> (hasta 5 req/s).
            Optimizado con <strong>caché jerárquica por Álbum / Release-Group</strong> para procesar bibliotecas enteras en minutos
            sin ralentizar el motor de audio DSP.
          </p>
        </div>

        {/* Resumen de estado de biblioteca */}
        {lib && (
          <div className="enrichment-stats-pills">
            <div className="stat-pill">
              <span className="stat-pill-label">Completadas:</span>
              <strong className="stat-pill-val">{lib.total_completed.toLocaleString("es-ES")}</strong>
            </div>
            <div className="stat-pill">
              <span className="stat-pill-label">Con Género:</span>
              <strong className="stat-pill-val" style={{ color: "var(--success)" }}>
                {lib.has_genre_count.toLocaleString("es-ES")}
              </strong>
              {lib.missing_genre_count > 0 && (
                <span className="stat-pill-sub">({lib.missing_genre_count} faltan)</span>
              )}
            </div>
            <div className="stat-pill">
              <span className="stat-pill-label">Enriquecidas:</span>
              <strong className="stat-pill-val" style={{ color: "var(--accent-primary)" }}>
                {lib.enriched_count.toLocaleString("es-ES")}
              </strong>
            </div>
          </div>
        )}
      </div>

      {errorMsg && (
        <div className="warn-banner">
          <AlertCircle size={16} /> {errorMsg}
        </div>
      )}

      {/* Barra de configuración y credenciales de Last.fm */}
      <div className="enrichment-config-bar">
        <div className="lastfm-status-line">
          <Key size={14} className="accent-icon" />
          <span>
            API de Last.fm:{" "}
            {lastfmSettings?.has_key ? (
              <strong style={{ color: "var(--success)" }}>Activa ({lastfmSettings.key_masked})</strong>
            ) : (
              <span style={{ color: "var(--text-muted)" }}>
                No configurada (MusicBrainz funciona de forma abierta al 100%; Last.fm aporta tags comunitarios extra)
              </span>
            )}
          </span>
          <button
            type="button"
            className="btn-text-action"
            onClick={() => setShowLastfmInput(!showLastfmInput)}
          >
            {showLastfmInput ? "Ocultar" : lastfmSettings?.has_key ? "Cambiar clave" : "Configurar API Key"}
          </button>
        </div>

        {showLastfmInput && (
          <div className="lastfm-input-box">
            <input
              type="text"
              placeholder="Pega aquí tu API Key gratuita de Last.fm..."
              value={lastfmKeyInput}
              onChange={(e) => setLastfmKeyInput(e.target.value)}
              className="lastfm-key-field"
            />
            <button
              type="button"
              className="btn-save-key"
              onClick={handleSaveLastFmKey}
              disabled={savingKey || !lastfmKeyInput.trim()}
            >
              {savingKey ? "Guardando..." : "Guardar en SQLite"}
            </button>
            <a
              href="https://www.last.fm/api/account/create"
              target="_blank"
              rel="noreferrer"
              className="lastfm-help-link"
            >
              <ExternalLink size={12} /> Obtener API Key gratis en last.fm
            </a>
          </div>
        )}
      </div>

      {/* Controles de Ejecución */}
      <div className="enrichment-controls-grid">
        <div className="enrichment-options-col">
          <span className="options-title">Modo de Selección de Canciones:</span>
          <div className="mode-btn-group">
            <button
              type="button"
              className={`mode-btn ${mode === "UNENRICHED_ONLY" ? "active" : ""}`}
              onClick={() => !isRunning && setMode("UNENRICHED_ONLY")}
              disabled={isRunning}
            >
              <Tag size={14} /> Solo pistas sin datos online
            </button>
            <button
              type="button"
              className={`mode-btn ${mode === "MISSING_GENRE_ONLY" ? "active" : ""}`}
              onClick={() => !isRunning && setMode("MISSING_GENRE_ONLY")}
              disabled={isRunning}
            >
              <AlertCircle size={14} /> Solo pistas sin género
            </button>
            <button
              type="button"
              className={`mode-btn ${mode === "ALL_TRACKS" ? "active" : ""}`}
              onClick={() => !isRunning && setMode("ALL_TRACKS")}
              disabled={isRunning}
            >
              <RefreshCw size={14} /> Toda la biblioteca
            </button>
          </div>

          <div className="coexistence-badge-note">
            <Layers size={13} className="accent-icon" />
            <span>
              <strong>Coexistencia Garantizada:</strong> Los metadatos locales (ID3/Vorbis) se preservan intactos. Si una pista ya tiene género o año local, se mantiene como principal y las etiquetas online se agregan en paralelo al perfil sin borrar nada.
            </span>
          </div>
        </div>

        <div className="enrichment-action-col">
          <div className="limit-inline-row">
            <span className="limit-label">Límite opcional de pistas:</span>
            <input
              type="number"
              min={1}
              max={100000}
              placeholder="Todas"
              value={maxTracks}
              onChange={(e) => setMaxTracks(e.target.value)}
              disabled={isRunning}
              className="enrichment-limit-input"
            />
          </div>

          <div className="action-buttons-group">
            {!isRunning && !isPaused ? (
              <button
                type="button"
                className="btn-start-enrichment"
                onClick={handleStart}
                disabled={loading || lib?.total_completed === 0}
              >
                <Play size={16} fill="currentColor" /> Iniciar Enriquecimiento Online
              </button>
            ) : isRunning ? (
              <div className="running-btn-row">
                <button type="button" className="btn-pause-enrichment" onClick={handlePause}>
                  <Pause size={16} /> Pausar
                </button>
                <button type="button" className="btn-stop-enrichment" onClick={handleStop}>
                  <Square size={16} /> Detener
                </button>
              </div>
            ) : (
              <div className="running-btn-row">
                <button type="button" className="btn-resume-enrichment" onClick={handleResume}>
                  <Play size={16} fill="currentColor" /> Reanudar
                </button>
                <button type="button" className="btn-stop-enrichment" onClick={handleStop}>
                  <Square size={16} /> Detener
                </button>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Monitor de Telemetría en Vivo */}
      {(isRunning || isPaused || (status && status.processed_tracks > 0)) && (
        <div className="enrichment-live-monitor">
          <div className="live-monitor-top">
            <div className="live-status-badge">
              <span className={`status-indicator-dot ${status?.state.toLowerCase()}`} />
              <strong>{status?.state}</strong>
              {status?.current_track && (
                <span className="current-track-label">
                  · Consultando: <em>{status.current_track}</em> ({status.current_artist} – {status.current_album})
                </span>
              )}
            </div>

            <div className="live-metrics-summary">
              <span>
                Progreso: <strong>{processed.toLocaleString("es-ES")}</strong> / {total.toLocaleString("es-ES")} ({progressPct}%)
              </span>
              <span>
                Enriquecidas: <strong style={{ color: "var(--success)" }}>{status?.enriched_tracks}</strong>
              </span>
              <span>
                Acierto Álbum Caché: <strong>{status?.cached_albums_hit}</strong>
              </span>
              <span>
                Velocidad: <strong>{status?.tracks_per_sec} pistas/s</strong>
              </span>
            </div>
          </div>

          <div className="progress-bar-track">
            <div className="progress-bar-fill" style={{ width: `${progressPct}%` }} />
          </div>

          <div className="live-monitor-footer">
            <small>
              Peticiones realizadas: MusicBrainz ({status?.api_calls_musicbrainz || 0} req) · Last.fm ({status?.api_calls_lastfm || 0} req)
            </small>
            {status?.last_error && (
              <small className="error-note">Incidencia: {status.last_error}</small>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
