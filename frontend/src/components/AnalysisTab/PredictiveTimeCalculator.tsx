import React from "react";
import { CheckCircle2, Clock } from "lucide-react";
import { PipelineEstimateResponse } from "../../types";

interface PredictiveTimeCalculatorProps {
  estimate: PipelineEstimateResponse | null;
  loading: boolean;
  error: string | null;
}

export function formatDuration(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return "0 min";
  if (sec < 60) return `~${Math.max(1, Math.round(sec))} s`;
  if (sec >= 86400) {
    const days = (sec / 86400).toFixed(1).replace(".", ",");
    return `~${days} días`;
  }
  const totalMins = Math.round(sec / 60);
  const hours = Math.floor(totalMins / 60);
  const mins = totalMins % 60;
  if (hours === 0) {
    return `~${mins} min`;
  }
  return mins > 0 ? `~${hours} h ${mins} min` : `~${hours} h`;
}

const CONFIDENCE_META: Record<string, { label: string; cls: string }> = {
  measured: { label: "Medido en tus ejecuciones", cls: "pcalc-conf--measured" },
  partial: { label: "Parcialmente medido", cls: "pcalc-conf--partial" },
  initial: { label: "Estimación inicial", cls: "pcalc-conf--initial" },
};

export const PredictiveTimeCalculator: React.FC<PredictiveTimeCalculatorProps> = ({
  estimate,
  loading,
  error,
}) => {
  if (loading && !estimate) {
    return (
      <div className="pcalc-card pcalc-card--loading">
        <div className="pcalc-head">
          <div className="pcalc-total-block">
            <span className="pcalc-kicker">
              <Clock size={14} />
              Tiempo estimado
            </span>
            <span className="pcalc-loading-text">Calculando…</span>
          </div>
        </div>
      </div>
    );
  }

  if (!estimate) {
    return (
      <div className="pcalc-card">
        <div className="pcalc-error-line">
          {error ? "No se pudo calcular la estimación" : "Sin datos de estimación disponibles"}
        </div>
      </div>
    );
  }

  const confMeta = CONFIDENCE_META[estimate.confidence] ?? CONFIDENCE_META.initial;
  const enabledPhases = estimate.phases.filter((p) => p.enabled);
  const barPhases = enabledPhases.filter((p) => p.seconds > 0);
  const totalSecs = estimate.total_seconds;
  const showRange =
    totalSecs > 0 &&
    (estimate.range_low_seconds > 0 || estimate.range_high_seconds > 0);

  return (
    <div className={`pcalc-card${loading ? " is-refreshing" : ""}`}>
      <div className="pcalc-head">
        <div className="pcalc-total-block">
          <span className="pcalc-kicker">
            <Clock size={14} />
            Tiempo estimado
          </span>
          <div className="pcalc-total-value">{formatDuration(totalSecs)}</div>
          {showRange && (
            <div className="pcalc-range">
              entre {formatDuration(estimate.range_low_seconds)} y{" "}
              {formatDuration(estimate.range_high_seconds)}
            </div>
          )}
        </div>

        <span
          className={`pcalc-conf-chip ${confMeta.cls}`}
          title="Se ajusta automáticamente con la velocidad real medida en cada ejecución del pipeline."
        >
          {confMeta.label}
        </span>
      </div>

      {estimate.nothing_to_do && (
        <div className="pcalc-uptodate-banner">
          <CheckCircle2 size={16} />
          <span>Todo al día · no hay pistas pendientes</span>
        </div>
      )}

      {barPhases.length > 0 && (
        <div className="pcalc-bar" role="img" aria-label="Distribución de tiempo por fases">
          {barPhases.map((p) => {
            const countText =
              p.items > 0 ? ` · ${p.items.toLocaleString("es-ES")} ${p.unit || "pistas"}` : "";
            const srcText = p.source === "measured" ? "medido" : "estimado";
            return (
              <div
                key={p.id}
                className={`pcalc-seg pcalc-seg--${p.id}`}
                style={{ flexGrow: p.seconds }}
                title={`${p.label}${countText} · ${formatDuration(p.seconds)} · ${srcText}`}
              />
            );
          })}
        </div>
      )}

      {enabledPhases.length > 0 && (
        <div className="pcalc-legend">
          {enabledPhases.map((p) => {
            const isSkipped = Boolean(p.skipped_reason);
            return (
              <div
                key={p.id}
                className={`pcalc-row${isSkipped ? " pcalc-row--skipped" : ""}`}
                title={p.note || undefined}
              >
                <div className="pcalc-row-left">
                  <span className={`pcalc-dot pcalc-seg--${p.id}`} />
                  <span className="pcalc-row-label">{p.label}</span>
                  {p.items > 0 && (
                    <span className="pcalc-row-count">
                      {p.items.toLocaleString("es-ES")} {p.unit || "pistas"}
                    </span>
                  )}
                  {p.note && <span className="pcalc-row-note">({p.note})</span>}
                </div>
                <span className="pcalc-row-time">
                  {isSkipped ? p.skipped_reason : formatDuration(p.seconds)}
                </span>
              </div>
            );
          })}
        </div>
      )}

      {error && <div className="pcalc-error-line">No se pudo calcular la estimación</div>}

      {estimate.note && <div className="pcalc-note">{estimate.note}</div>}
    </div>
  );
};
