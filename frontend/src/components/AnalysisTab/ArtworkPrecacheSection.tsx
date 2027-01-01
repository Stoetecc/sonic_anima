import React, { useState } from "react";
import { Image as ImageIcon, Pause, Play, RefreshCw, Square, Trash2 } from "lucide-react";
import { apiClient } from "../../api/client";
import { ArtworkPrecacheStatusResponse, PipelineStatusResponse } from "../../types";

interface ArtworkPrecacheSectionProps {
  artworkStatus: ArtworkPrecacheStatusResponse | null;
  pipelineStatus: PipelineStatusResponse | null;
  onStatusChange: (next: ArtworkPrecacheStatusResponse) => void;
}

function formatSyncEta(sec?: number | null): string | null {
  if (sec === undefined || sec === null || sec <= 0) return null;
  if (sec < 60) return `~${Math.round(sec)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `~${m}m ${s}s`;
}

function formatBytes(bytes?: number | null): string {
  const val = Number(bytes || 0);
  if (val <= 0) return "0 KB";
  if (val < 1024 * 1024) return `${(val / 1024).toFixed(1)} KB`;
  if (val < 1024 * 1024 * 1024) return `${(val / (1024 * 1024)).toFixed(1)} MB`;
  return `${(val / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export const ArtworkPrecacheSection: React.FC<ArtworkPrecacheSectionProps> = ({
  artworkStatus,
  pipelineStatus,
  onStatusChange,
}) => {
  const [artworkBusy, setArtworkBusy] = useState(false);
  const [artworkMsg, setArtworkMsg] = useState<string | null>(null);
  const [artworkErr, setArtworkErr] = useState<string | null>(null);
  const [confirmClearArtworkCache, setConfirmClearArtworkCache] = useState(false);

  const isArtworkRunning =
    artworkStatus?.state === "RUNNING" || artworkStatus?.state === "STOPPING";
  const isArtworkPaused = artworkStatus?.state === "PAUSED";
  const isArtworkActive = isArtworkRunning || isArtworkPaused;

  const isPipelineRunning =
    pipelineStatus?.state === "RUNNING" || pipelineStatus?.state === "PAUSED";

  const artSummary = artworkStatus?.summary;
  const pipeCounts = pipelineStatus?.library_counts;

  const artTotalTracks =
    (isArtworkActive ? artSummary?.total_tracks : pipeCounts?.total_tracks ?? artSummary?.total_tracks) ?? 0;

  const artCachedTotal = isArtworkActive
    ? artSummary?.cached_total ?? 0
    : isPipelineRunning
    ? Math.max(artSummary?.cached_total ?? 0, pipeCounts?.artwork_cached_total ?? 0)
    : artSummary?.cached_total ?? pipeCounts?.artwork_cached_total ?? 0;

  const artCachedFound = isArtworkActive
    ? artSummary?.cached_found ?? 0
    : isPipelineRunning
    ? Math.max(artSummary?.cached_found ?? 0, pipeCounts?.artwork_cached_found ?? 0)
    : artSummary?.cached_found ?? pipeCounts?.artwork_cached_found ?? 0;

  const artCachedNone = isArtworkActive
    ? artSummary?.cached_none ?? 0
    : isPipelineRunning
    ? Math.max(artSummary?.cached_none ?? 0, pipeCounts?.artwork_cached_none ?? 0)
    : artSummary?.cached_none ?? pipeCounts?.artwork_cached_none ?? 0;

  const artUnique = isArtworkActive
    ? artSummary?.unique_artworks ?? 0
    : isPipelineRunning
    ? Math.max(artSummary?.unique_artworks ?? 0, pipeCounts?.artwork_unique ?? 0)
    : artSummary?.unique_artworks ?? pipeCounts?.artwork_unique ?? 0;

  const artPendingTracks = Math.max(0, artTotalTracks - artCachedTotal);
  const artCoveragePct =
    artTotalTracks > 0 ? Math.min(100, Math.round((artCachedTotal / artTotalTracks) * 100)) : 0;

  const handleStartArtworkPrecache = async (forceRefresh: boolean) => {
    try {
      setArtworkBusy(true);
      setArtworkErr(null);
      setArtworkMsg(null);
      setConfirmClearArtworkCache(false);
      const res = await apiClient.startArtworkPrecache({ force_refresh: forceRefresh, workers: 6 });
      onStatusChange(res);
    } catch (err: any) {
      setArtworkErr(err?.message || "No se pudo iniciar el pre-procesado de carátulas.");
    } finally {
      setArtworkBusy(false);
    }
  };

  const handlePauseArtworkPrecache = async () => {
    try {
      const res = await apiClient.pauseArtworkPrecache();
      onStatusChange(res);
    } catch (err: any) {
      setArtworkErr(err?.message || "Error al pausar el pre-procesado de carátulas.");
    }
  };

  const handleResumeArtworkPrecache = async () => {
    try {
      const res = await apiClient.resumeArtworkPrecache();
      onStatusChange(res);
    } catch (err: any) {
      setArtworkErr(err?.message || "Error al reanudar el pre-procesado de carátulas.");
    }
  };

  const handleStopArtworkPrecache = async () => {
    try {
      const res = await apiClient.stopArtworkPrecache();
      onStatusChange(res);
    } catch (err: any) {
      setArtworkErr(err?.message || "Error al detener el pre-procesado de carátulas.");
    }
  };

  const handleClearArtworkCache = async () => {
    try {
      setArtworkBusy(true);
      setArtworkErr(null);
      setArtworkMsg(null);
      const res = await apiClient.clearArtworkCache();
      onStatusChange(res);
      setConfirmClearArtworkCache(false);
      setArtworkMsg("Caché local de previews WebP vaciada correctamente.");
    } catch (err: any) {
      setArtworkErr(err?.message || "Error al limpiar la caché de carátulas.");
    } finally {
      setArtworkBusy(false);
    }
  };

  return (
    <div className="config-block artwork-precache-block artwork-standalone-section">
      <div className="lastfm-sync-header">
        <div className="config-block-header">
          <ImageIcon size={18} className="text-cyan" />
          <h4 className="config-block-title">
            Previews de Carátulas WebP (Caché Local)
          </h4>
        </div>
        <div className="lastfm-account-pills">
          <span className="lastfm-badge connected">
            Solo previews WebP ({artSummary?.sm_max_px ?? 128} px / {artSummary?.md_max_px ?? 320} px)
          </span>
        </div>
      </div>

      <p className="lastfm-sync-desc">
        Las pistas nuevas o re-analizadas ya generan sus previews WebP automáticamente{" "}
        <strong>en una sola lectura durante el análisis DSP</strong>. Esta utilidad independiente sirve
        para pre-procesar por lotes las canciones que ya estaban en tu biblioteca o gestionar la caché
        en SSD local (<strong>nunca guarda imágenes a resolución completa</strong>).
      </p>

      <div className="lastfm-kpi-grid">
        <div className="lastfm-kpi-pill">
          <span className="kpi-lbl">Cobertura en Caché</span>
          <strong className="kpi-num text-cyan">
            {artCachedTotal.toLocaleString("es-ES")} / {artTotalTracks.toLocaleString("es-ES")}
            {artTotalTracks > 0 && <small className="kpi-sub"> ({artCoveragePct}%)</small>}
          </strong>
        </div>
        <div className="lastfm-kpi-pill">
          <span className="kpi-lbl">Con / Sin Portada</span>
          <strong className="kpi-num">
            {artCachedFound.toLocaleString("es-ES")}
            <small className="kpi-sub">
              {" "}
              con arte · {artCachedNone.toLocaleString("es-ES")} sin arte
            </small>
          </strong>
        </div>
        <div className="lastfm-kpi-pill">
          <span className="kpi-lbl">Previews Únicas</span>
          <strong className="kpi-num">{artUnique.toLocaleString("es-ES")}</strong>
        </div>
        <div className="lastfm-kpi-pill">
          <span className="kpi-lbl">Espacio en Disco</span>
          <strong className="kpi-num">{formatBytes(artSummary?.disk_bytes)}</strong>
        </div>
      </div>

      {artTotalTracks > 0 && (
        <div className="ats-kpi-bar" style={{ marginTop: 0 }}>
          <div
            className="ats-kpi-bar-fill"
            style={{ width: `${artCoveragePct}%`, backgroundColor: "#38bdf8" }}
          />
        </div>
      )}

      <div className="lastfm-sync-controls-row">
        <span className="artwork-pending-hint">
          {artTotalTracks === 0
            ? "Sin pistas indexadas todavía."
            : artPendingTracks > 0
            ? `${artPendingTracks.toLocaleString("es-ES")} pistas pendientes de generar preview.`
            : "Toda la biblioteca tiene su preview verificada en caché."}
        </span>

        <div className="lastfm-sync-buttons">
          {!isArtworkActive ? (
            <>
              <button
                type="button"
                className="btn-lastfm-sync cyan"
                disabled={artworkBusy || artPendingTracks === 0}
                onClick={() => handleStartArtworkPrecache(false)}
                title={
                  artPendingTracks === 0
                    ? "Todas las pistas ya están cacheadas (usa Regenerar Todas si quieres reconstruirlas)"
                    : "Extrae y genera previews WebP solo para las pistas aún no cacheadas"
                }
              >
                <ImageIcon size={14} />
                <span>Pre-procesar Pendientes</span>
              </button>
              <button
                type="button"
                className="btn-lastfm-sync secondary"
                disabled={artworkBusy || artTotalTracks === 0}
                onClick={() => handleStartArtworkPrecache(true)}
                title="Relee todas las pistas desde disco y regenera las previews WebP"
              >
                <RefreshCw size={14} />
                <span>Regenerar Todas</span>
              </button>
              {!confirmClearArtworkCache ? (
                <button
                  type="button"
                  className="btn-lastfm-sync subtle"
                  disabled={
                    artworkBusy || (artCachedTotal === 0 && (artSummary?.disk_bytes ?? 0) === 0)
                  }
                  onClick={() => setConfirmClearArtworkCache(true)}
                  title="Elimina todas las previews WebP cacheadas en disco y su índice"
                >
                  <Trash2 size={14} />
                  <span>Limpiar Caché</span>
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    className="btn-lastfm-sync danger"
                    disabled={artworkBusy}
                    onClick={handleClearArtworkCache}
                  >
                    <Trash2 size={14} />
                    <span>Confirmar Limpieza</span>
                  </button>
                  <button
                    type="button"
                    className="btn-lastfm-sync subtle"
                    disabled={artworkBusy}
                    onClick={() => setConfirmClearArtworkCache(false)}
                  >
                    <span>Cancelar</span>
                  </button>
                </>
              )}
            </>
          ) : (
            <>
              {isArtworkPaused ? (
                <button
                  type="button"
                  className="btn-lastfm-sync cyan"
                  onClick={handleResumeArtworkPrecache}
                >
                  <Play size={14} fill="currentColor" />
                  <span>Reanudar</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="btn-lastfm-sync secondary"
                  onClick={handlePauseArtworkPrecache}
                  disabled={artworkStatus?.state === "STOPPING"}
                >
                  <Pause size={14} />
                  <span>Pausar</span>
                </button>
              )}
              <button
                type="button"
                className="btn-lastfm-sync danger"
                onClick={handleStopArtworkPrecache}
                disabled={artworkStatus?.state === "STOPPING"}
              >
                <Square size={14} />
                <span>Detener</span>
              </button>
            </>
          )}
        </div>
      </div>

      {(isArtworkActive ||
        (artworkStatus &&
          artworkStatus.processed > 0 &&
          (artworkStatus.state === "COMPLETED" || artworkStatus.state === "ERROR"))) && (
        <div className="lastfm-live-progress">
          <div className="live-progress-meta">
            <span>
              Estado: <strong>{artworkStatus?.state}</strong> ·{" "}
              <strong>{artworkStatus?.processed.toLocaleString("es-ES")}</strong> /{" "}
              {(artworkStatus?.total_targets ?? 0).toLocaleString("es-ES")} pistas (
              {artworkStatus?.progress_pct.toFixed(1)}%)
            </span>
            <span>
              Con portada: <strong>{artworkStatus?.found.toLocaleString("es-ES")}</strong> · Sin arte:{" "}
              <strong>{artworkStatus?.missing_art.toLocaleString("es-ES")}</strong>
              {(artworkStatus?.unavailable ?? 0) > 0 && (
                <> · Inaccesibles: {artworkStatus?.unavailable.toLocaleString("es-ES")}</>
              )}
              {artworkStatus && artworkStatus.items_per_sec > 0 && (
                <> · {artworkStatus.items_per_sec} pistas/s</>
              )}
              {formatSyncEta(artworkStatus?.eta_seconds) && (
                <> · ETA {formatSyncEta(artworkStatus?.eta_seconds)}</>
              )}
            </span>
          </div>
          <div className="progress-bar-track">
            <div
              className="progress-bar-fill"
              style={{ width: `${Math.min(100, artworkStatus?.progress_pct ?? 0)}%` }}
            />
          </div>
          {artworkStatus?.current_track && (
            <div className="artwork-current-track" title={artworkStatus.current_track}>
              Procesando: {artworkStatus.current_track}
            </div>
          )}
        </div>
      )}

      {artworkMsg && <div className="lastfm-feedback-ok">{artworkMsg}</div>}
      {(artworkErr || artworkStatus?.last_error) && (
        <div className="lastfm-feedback-err">{artworkErr || artworkStatus?.last_error}</div>
      )}
    </div>
  );
};
