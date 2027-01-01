import React, { useState } from "react";
import {
  AlertCircle,
  Check,
  Clock,
  Cpu,
  Layers,
  Play,
  RefreshCw,
  Sparkles,
  Square,
  X,
  Zap,
} from "lucide-react";
import { apiClient } from "../../api/client";
import {
  AlgorithmType,
  FeatureSpaceType,
  PrecomputeStatusResponse,
  ScalingType,
} from "../../types";

interface PrecomputeModalProps {
  isOpen: boolean;
  onClose: () => void;
  currentAlgorithm?: AlgorithmType;
  currentScaling?: ScalingType;
  currentFeatureSpace?: FeatureSpaceType;
  onApplyCombo?: (algo: AlgorithmType, scaling: ScalingType, space: FeatureSpaceType) => void;
  cacheStatus: PrecomputeStatusResponse | null;
  onRefreshStatus: () => void;
  onStatusUpdate?: (status: PrecomputeStatusResponse) => void;
}

function formatTime(seconds?: number | null): string {
  if (seconds === undefined || seconds === null) return "--";
  const totalSecs = Math.round(seconds);
  if (totalSecs < 60) return `${totalSecs}s`;
  const mins = Math.floor(totalSecs / 60);
  const secs = totalSecs % 60;
  return `${mins}m ${secs.toString().padStart(2, "0")}s`;
}

export const PrecomputeModal: React.FC<PrecomputeModalProps> = ({
  isOpen,
  onClose,
  onApplyCombo,
  cacheStatus,
  onRefreshStatus,
  onStatusUpdate,
}) => {
  const [includeConstellations, setIncludeConstellations] = useState<boolean>(true);
  const [fullConstellationSweep, setFullConstellationSweep] = useState<boolean>(false);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);

  React.useEffect(() => {
    if (!isOpen || !cacheStatus?.is_active) return;
    let failCount = 0;
    const interval = setInterval(async () => {
      try {
        const res = await apiClient.fetchPrecomputeStatus();
        failCount = 0;
        if (onStatusUpdate) onStatusUpdate(res);
      } catch {
        failCount++;
        if (failCount >= 2) {
          setActionError("El servicio de fondo se ha detenido inesperadamente.");
        }
      }
    }, 1500);
    return () => clearInterval(interval);
  }, [isOpen, cacheStatus?.is_active, onStatusUpdate]);

  if (!isOpen) return null;

  const isCancelling =
    (cacheStatus?.status === "CANCELLED" && (cacheStatus?.is_active ?? false)) || false;
  const isRunning = cacheStatus?.is_active ?? false;
  const matrix = cacheStatus?.matrix ?? {};
  const constelMatrix = cacheStatus?.constellation_matrix ?? {};

  const umapCached = matrix?.umap?.robust?.ultra_hybrid ?? (cacheStatus?.cached_count ?? 0) > 0;
  const constelBaseCached =
    constelMatrix?.umap?.robust?.ultra_hybrid ?? (cacheStatus?.constellations_cached_count ?? 0) > 0;

  const needProj = !umapCached;
  const needConstel = includeConstellations && (!constelBaseCached || fullConstellationSweep);
  const hasPendingWork = needProj || needConstel;

  const totalCount = cacheStatus?.total_count ?? 1;
  const cachedCount = cacheStatus?.cached_count ?? (umapCached ? 1 : 0);
  const percentComplete = totalCount > 0 ? Math.round((cachedCount / totalCount) * 100) : 0;
  const currentRunning = cacheStatus?.current_combination;

  const handleStart = async (forceRefresh: boolean) => {
    setActionError(null);
    setIsSubmitting(true);
    try {
      const res = await apiClient.startPrecompute({
        algorithms: ["umap"],
        scalings: ["robust"],
        feature_spaces: ["ultra_hybrid"],
        force_refresh: forceRefresh,
        include_constellations: includeConstellations,
        full_constellation_sweep: includeConstellations && fullConstellationSweep,
      });
      if (onStatusUpdate) {
        onStatusUpdate(res);
      }
      onRefreshStatus();
    } catch (err: unknown) {
      setActionError(err instanceof Error ? err.message : "Error al iniciar preprocesamiento");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleCancel = async () => {
    setActionError(null);
    setIsSubmitting(true);
    try {
      const res = await apiClient.cancelPrecompute();
      if (onStatusUpdate) {
        onStatusUpdate(res);
      }
      onRefreshStatus();
    } catch (err: unknown) {
      setActionError(err instanceof Error ? err.message : "Error al cancelar");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="precompute-modal-overlay" onClick={onClose}>
      <div
        className="precompute-modal-card"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
      >
        {/* Encabezado */}
        <div className="precompute-modal-header">
          <div className="precompute-modal-title-row">
            <div className="precompute-modal-icon-badge">
              <Zap size={22} className="text-amber-400" />
            </div>
            <div>
              <h2>Centro de Caché: Mapa 3D y Constelaciones</h2>
              <p className="precompute-modal-sub">
                Pre-calcula la proyección canónica <strong>UMAP 3D Ultra-Híbrida</strong> (DSP + MERT
                1024D + CLAP 512D) y los clústeres <strong>HDBSCAN 3D</strong> para apertura instantánea en 0 ms.
              </p>
            </div>
          </div>
          <button
            type="button"
            className="btn-modal-close"
            onClick={onClose}
            aria-label="Cerrar modal"
          >
            <X size={20} />
          </button>
        </div>

        {/* Tarjetas resumen de estado */}
        <div className="precompute-stats-grid">
          <div className="precompute-stat-card">
            <span className="stat-label">Proyección UMAP 3D</span>
            <div className={`stat-value ${umapCached ? "text-emerald-400" : "text-amber-300"}`}>
              {umapCached ? "Lista" : "Pendiente"}
            </div>
            <span className="stat-sub">Ultra-Híbrido · Escalado Robusto</span>
          </div>

          <div className="precompute-stat-card">
            <span className="stat-label">Constelaciones HDBSCAN</span>
            <div
              className={`stat-value ${constelBaseCached ? "text-emerald-400" : "text-amber-300"}`}
            >
              {constelBaseCached ? "Listas" : "Pendiente"}
            </div>
            <span className="stat-sub">3D Visual · Cascos P85 & MST</span>
          </div>

          <div className="precompute-stat-card">
            <span className="stat-label">Latencia en Caché</span>
            <div className="stat-value text-cyan-400">0 ms</div>
            <span className="stat-sub">Lectura directa .npy / .json.gz</span>
          </div>

          <div className="precompute-stat-card">
            <span className="stat-label">Estado del Motor</span>
            <div className="stat-value">
              {isCancelling ? (
                <span className="status-pill-cancelled text-amber-400">
                  <RefreshCw size={13} className="spin" /> Deteniendo...
                </span>
              ) : isRunning ? (
                <span className="status-pill-running">
                  <RefreshCw size={13} className="spin" /> Calculando...
                </span>
              ) : cacheStatus?.status === "ERROR" ? (
                <span className="status-pill-error text-rose-400">
                  <AlertCircle size={13} /> Error
                </span>
              ) : cacheStatus?.status === "CANCELLED" ? (
                <span className="status-pill-cancelled text-amber-400">Detenido</span>
              ) : umapCached && constelBaseCached ? (
                <span className="status-pill-ready">
                  <Check size={13} /> 100% Caliente
                </span>
              ) : (
                <span className="status-pill-idle">En reposo</span>
              )}
            </div>
            <span className="stat-sub">
              {isCancelling
                ? "Finalizando paso actual..."
                : isRunning
                ? "Procesando caché 3D..."
                : "Listo para procesar"}
            </span>
          </div>
        </div>

        {/* Panel de progreso en vivo si está activo */}
        {isRunning && (
          <div className="precompute-progress-panel">
            <div className="progress-header">
              <div className="progress-combo-info">
                <span className="progress-label">Procesando ahora:</span>
                <span className="progress-combo-badge">
                  <strong>{currentRunning?.algorithm?.toUpperCase() || "UMAP"} 3D</strong> ·{" "}
                  {currentRunning?.feature_space || "ultra_hybrid"} ·{" "}
                  {currentRunning?.scaling || "robust"}
                  {currentRunning?.step === "constellations" && (
                    <span className="progress-constel-indicator">
                      <Sparkles size={11} className="inline mr-1 text-amber-400" /> HDBSCAN 3D
                    </span>
                  )}
                </span>
              </div>
              <div className="progress-timers">
                <span>
                  <Clock size={13} /> Transcurrido:{" "}
                  <strong>{formatTime(cacheStatus?.elapsed_seconds)}</strong>
                </span>
                <span>
                  Restante estimado: <strong>{formatTime(cacheStatus?.eta_seconds)}</strong>
                </span>
              </div>
            </div>

            <div className="progress-track-bar">
              <div
                className="progress-fill-bar"
                style={{ width: `${Math.max(8, percentComplete)}%` }}
              />
            </div>

            <div className="progress-actions-row">
              <span className="progress-hint">
                {isCancelling
                  ? "⏳ Deteniendo el motor al finalizar la operación en curso para asegurar la integridad de la caché..."
                  : "💡 Puedes cerrar esta ventana; el cálculo continuará en segundo plano."}
              </span>
              <button
                type="button"
                className="btn-precompute-cancel"
                onClick={handleCancel}
                disabled={isSubmitting || isCancelling}
              >
                <Square size={14} />
                <span>{isCancelling ? "Deteniendo..." : "Detener proceso"}</span>
              </button>
            </div>
          </div>
        )}

        {/* Controles de lanzamiento (si no está corriendo) */}
        {!isRunning && (
          <div className="precompute-launch-panel">
            <div className="launch-filters-row">
              <label
                className="checkbox-pill highlight-pill"
                title="Precalcular también cascos convexos P85, líneas MST y etiquetas semánticas CLAP con HDBSCAN 3D"
              >
                <input
                  type="checkbox"
                  checked={includeConstellations}
                  onChange={(e) => setIncludeConstellations(e.target.checked)}
                />
                <Sparkles size={13} className="text-amber-400" />
                <span>+ Constelaciones HDBSCAN 3D</span>
              </label>
              {includeConstellations && (
                <label
                  className="checkbox-pill highlight-pill"
                  title="Precomputa las 46 variantes de tamaño de cúmulo (10..120 pistas + absorción de polvo estelar) en 3D Visual para deslizar la escala en 0 ms"
                >
                  <input
                    type="checkbox"
                    checked={fullConstellationSweep}
                    onChange={(e) => setFullConstellationSweep(e.target.checked)}
                  />
                  <Zap size={13} className="text-cyan-400" />
                  <span>Escala Completa HDBSCAN (10..120 + Polvo · 46 variantes)</span>
                </label>
              )}
            </div>

            <div className="launch-buttons-row">
              <button
                type="button"
                className="btn-precompute-primary"
                onClick={() => handleStart(false)}
                disabled={isSubmitting || !hasPendingWork}
                title={
                  hasPendingWork
                    ? "Generar la proyección UMAP 3D y constelaciones pendientes"
                    : "La proyección y constelación base ya están en caché"
                }
              >
                <Play size={15} />
                <span>
                  {!hasPendingWork
                    ? "✓ Caché 3D Lista"
                    : fullConstellationSweep && includeConstellations
                    ? "Preprocesar Mapa + Escala HDBSCAN (46)"
                    : "Preprocesar Pendientes"}
                </span>
              </button>

              <button
                type="button"
                className="btn-precompute-secondary"
                onClick={() => handleStart(true)}
                disabled={isSubmitting}
                title="Recalcular UMAP 3D y Constelaciones HDBSCAN desde cero sobrescribiendo la caché"
              >
                <RefreshCw size={14} />
                <span>Recalcular Caché desde Cero</span>
              </button>
            </div>
          </div>
        )}

        {(actionError || cacheStatus?.error_message) && (
          <div className="precompute-error-box">
            <AlertCircle size={15} />
            <span>{actionError || cacheStatus?.error_message}</span>
          </div>
        )}

        {/* Resumen de arquitectura canónica */}
        <div className="precompute-matrix-section">
          <div className="matrix-tabs-header">
            <span className="matrix-title">
              <Layers size={15} /> Configuración Canónica Activa en Disco:
            </span>
          </div>
          <div className="matrix-table-wrapper">
            <table className="precompute-matrix-table">
              <thead>
                <tr>
                  <th className="algo-header-cell">Componente</th>
                  <th className="col-header-cell">Especificación</th>
                  <th className="col-header-cell">Estado en Disco</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td className="row-algo-cell">
                    <div className="algo-name-block">
                      <strong>UMAP 3D Ultra-Híbrido</strong>
                      <span className="algo-sub-desc">DSP + MERT 1024D + CLAP 512D · Escalado Robusto</span>
                    </div>
                  </td>
                  <td className="matrix-data-cell">
                    <span className="badge-active-tag">Motor Único 3D</span>
                  </td>
                  <td className="matrix-data-cell">
                    <div className={`combo-cell-content ${umapCached ? "cached" : "missing"}`}>
                      {umapCached ? (
                        <div className="cached-cell-row">
                          <span className="badge-cached">
                            <Check size={11} /> En disco (.npy)
                          </span>
                          {onApplyCombo && (
                            <button
                              type="button"
                              className="btn-apply-cell"
                              onClick={() => {
                                onApplyCombo("umap", "robust", "ultra_hybrid");
                                onClose();
                              }}
                            >
                              Ver
                            </button>
                          )}
                        </div>
                      ) : (
                        <span className="badge-missing">○ Pendiente</span>
                      )}
                    </div>
                  </td>
                </tr>
                <tr>
                  <td className="row-algo-cell">
                    <div className="algo-name-block">
                      <strong>Constelaciones HDBSCAN</strong>
                      <span className="algo-sub-desc">Espacio 3D Visual · Cascos P85 + Puentes MST</span>
                    </div>
                  </td>
                  <td className="matrix-data-cell">
                    <span className="badge-active-tag">Base (35) / Escala 10..120</span>
                  </td>
                  <td className="matrix-data-cell">
                    <div className={`combo-cell-content ${constelBaseCached ? "cached" : "missing"}`}>
                      {constelBaseCached ? (
                        <span className="badge-cached">
                          <Check size={11} /> Base en disco (.json.gz)
                        </span>
                      ) : (
                        <span className="badge-missing">○ Pendiente</span>
                      )}
                    </div>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Pie de modal */}
        <div className="precompute-modal-footer">
          <div className="footer-tip">
            <Cpu size={14} className="text-cyan-400" />
            <span>
              <strong>Arquitectura optimizada:</strong> Al precalcular solo UMAP 3D Ultra-Híbrido y
              HDBSCAN 3D, el cálculo base tarda ~15–25 s y el barrido completo (46 variantes) apenas ~35–60 s.
            </span>
          </div>
          <button type="button" className="btn-modal-close-footer" onClick={onClose}>
            Cerrar
          </button>
        </div>
      </div>
    </div>
  );
};
