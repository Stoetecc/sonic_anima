import React, { useEffect, useRef, useState } from "react";
import { Cpu } from "lucide-react";
import { apiClient } from "../../api/client";
import {
  SystemMetricsIntervalSec,
  SystemMetricsMemUnit,
  SystemMetricsResponse,
} from "../../types";
import { useUiPreferences } from "../../utils/uiPreferences";
import "./SystemMetricsBar.css";

interface SystemMetricsBarProps {
  isBackendConnected: boolean;
}

const INTERVAL_OPTIONS: readonly SystemMetricsIntervalSec[] = [1, 3, 5];
const UNIT_OPTIONS: readonly { value: SystemMetricsMemUnit; label: string; title: string }[] = [
  { value: "gb", label: "GB", title: "Mostrar RAM y VRAM en GB libres" },
  { value: "pct", label: "%", title: "Mostrar RAM y VRAM en porcentaje" },
];

function getLevelClass(value: number | null | undefined, warn: number, crit: number): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "";
  }
  if (value >= crit) return "level-crit";
  if (value >= warn) return "level-warn";
  return "";
}

function formatGb(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  return val >= 10 ? val.toFixed(1) : val.toFixed(2);
}

function formatPct(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  return `${Math.round(val)}%`;
}

function formatMemValue(
  freeGb: number | null | undefined,
  usedPct: number | null | undefined,
  unit: SystemMetricsMemUnit,
  pctMode: "used" | "free"
): string {
  if (unit === "gb") {
    return `${formatGb(freeGb)} GB`;
  }
  if (usedPct === null || usedPct === undefined || Number.isNaN(usedPct)) {
    return "--";
  }
  if (pctMode === "free") {
    const freePct = Math.max(0, Math.min(100, 100 - usedPct));
    return `${Math.round(freePct)}% lib`;
  }
  return `${Math.round(usedPct)}%`;
}

export const SystemMetricsBar: React.FC<SystemMetricsBarProps> = ({ isBackendConnected }) => {
  const [prefs, updatePref] = useUiPreferences();
  const [metrics, setMetrics] = useState<SystemMetricsResponse | null>(null);
  const [isStale, setIsStale] = useState<boolean>(false);
  const timerRef = useRef<number | null>(null);

  const visible = prefs.sysMetricsVisible;
  const intervalSec = prefs.sysMetricsIntervalSec;
  const memUnit = prefs.sysMetricsMemUnit;
  const pctMode = prefs.sysMetricsPctMode;
  const showGpuTemp = prefs.sysMetricsShowGpuTemp;

  const handleToggleMemUnit = () => {
    updatePref("sysMetricsMemUnit", memUnit === "gb" ? "pct" : "gb");
  };

  const handleMemChipKeyDown = (e: React.KeyboardEvent<HTMLSpanElement>) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      handleToggleMemUnit();
    }
  };

  useEffect(() => {
    if (!visible) {
      return;
    }

    let cancelled = false;
    let inFlight = false;

    const clearPending = () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
    };

    const scheduleNext = () => {
      clearPending();
      if (cancelled || !isBackendConnected || document.visibilityState !== "visible") {
        return;
      }
      timerRef.current = window.setTimeout(() => {
        void pollOnce();
      }, intervalSec * 1000);
    };

    const pollOnce = async () => {
      if (cancelled || inFlight || !isBackendConnected || document.visibilityState !== "visible") {
        return;
      }
      inFlight = true;
      try {
        const data = await apiClient.fetchSystemMetrics(4000);
        if (!cancelled) {
          setMetrics(data);
          setIsStale(false);
        }
      } catch {
        if (!cancelled) {
          setIsStale(true);
        }
      } finally {
        inFlight = false;
        scheduleNext();
      }
    };

    const handleVisibilityChange = () => {
      if (document.visibilityState === "visible") {
        void pollOnce();
      } else {
        clearPending();
      }
    };

    document.addEventListener("visibilitychange", handleVisibilityChange);
    if (isBackendConnected && document.visibilityState === "visible") {
      void pollOnce();
    }

    return () => {
      cancelled = true;
      clearPending();
      document.removeEventListener("visibilitychange", handleVisibilityChange);
    };
  }, [visible, intervalSec, isBackendConnected]);

  if (!visible) {
    return null;
  }

  const staleClass = !isBackendConnected || isStale ? "is-stale" : "";
  const hostLabel = metrics?.hostname ? `Servidor ${metrics.hostname}` : "Servidor";

  const cpuTitle = metrics
    ? `${hostLabel} · CPU: ${metrics.cpu_pct.toFixed(1)}%${metrics.cpu_cores ? ` (${metrics.cpu_cores} hilos)` : ""}`
    : "Uso de CPU del servidor";

  const ramTitle = metrics
    ? `${hostLabel} · RAM libre: ${metrics.ram_free_gb.toFixed(2)} GB / ${metrics.ram_total_gb.toFixed(1)} GB (${metrics.ram_used_pct.toFixed(1)}% en uso) · Clic para alternar GB / %`
    : "Memoria RAM del servidor (clic para alternar GB / %)";

  const vramTitle =
    metrics && metrics.gpu_available
      ? `${metrics.gpu_name ?? "GPU"} · VRAM libre: ${formatGb(metrics.vram_free_gb)} GB / ${formatGb(metrics.vram_total_gb)} GB (${metrics.vram_used_pct?.toFixed(1) ?? "--"}% en uso) · Clic para alternar GB / %`
      : "Memoria VRAM de la GPU (clic para alternar GB / %)";

  const gpuTitle =
    metrics && metrics.gpu_available
      ? `${metrics.gpu_name ?? "GPU"} · Carga GPU: ${metrics.gpu_util_pct !== null ? `${metrics.gpu_util_pct.toFixed(0)}%` : "N/D"}${metrics.gpu_temp_c !== null ? ` · ${metrics.gpu_temp_c} °C` : ""}`
      : "Uso de GPU del servidor";

  return (
    <div
      className="sys-metrics-bar"
      role="status"
      aria-label={`Telemetría de hardware (${hostLabel})`}
    >
      <div className="sys-metrics-items">
        <span
          className={`sys-metric-chip ${getLevelClass(metrics?.cpu_pct, 70, 90)} ${staleClass}`}
          title={cpuTitle}
        >
          <Cpu size={12} className="sys-metric-icon" />
          <span className="sys-metric-label">CPU</span>
          <span className="sys-metric-val">{formatPct(metrics?.cpu_pct)}</span>
        </span>

        <span
          role="button"
          tabIndex={0}
          className={`sys-metric-chip is-interactive ${getLevelClass(metrics?.ram_used_pct, 75, 90)} ${staleClass}`}
          title={ramTitle}
          onClick={handleToggleMemUnit}
          onKeyDown={handleMemChipKeyDown}
        >
          <span className="sys-metric-label">RAM</span>
          <span className="sys-metric-val">
            {formatMemValue(metrics?.ram_free_gb, metrics?.ram_used_pct, memUnit, pctMode)}
          </span>
        </span>

        {metrics?.gpu_available && (
          <>
            <span
              role="button"
              tabIndex={0}
              className={`sys-metric-chip is-interactive ${getLevelClass(metrics.vram_used_pct, 75, 90)} ${staleClass}`}
              title={vramTitle}
              onClick={handleToggleMemUnit}
              onKeyDown={handleMemChipKeyDown}
            >
              <span className="sys-metric-label">VRAM</span>
              <span className="sys-metric-val">
                {formatMemValue(metrics.vram_free_gb, metrics.vram_used_pct, memUnit, pctMode)}
              </span>
            </span>

            {metrics.gpu_util_pct !== null && (
              <span
                className={`sys-metric-chip ${getLevelClass(metrics.gpu_util_pct, 75, 93)} ${staleClass}`}
                title={gpuTitle}
              >
                <span className="sys-metric-label">GPU</span>
                <span className="sys-metric-val">
                  {formatPct(metrics.gpu_util_pct)}
                  {showGpuTemp && metrics.gpu_temp_c !== null && (
                    <span className="sys-metric-temp"> · {metrics.gpu_temp_c}°C</span>
                  )}
                </span>
              </span>
            )}
          </>
        )}
      </div>

      <span className="sys-metric-sep" aria-hidden="true" />

      <div className="sys-metrics-rate" role="group" aria-label="Unidad de memoria RAM y VRAM">
        {UNIT_OPTIONS.map((opt) => (
          <button
            key={opt.value}
            type="button"
            className={memUnit === opt.value ? "sys-rate-btn active" : "sys-rate-btn"}
            onClick={() => updatePref("sysMetricsMemUnit", opt.value)}
            title={opt.title}
            aria-pressed={memUnit === opt.value}
          >
            {opt.label}
          </button>
        ))}
      </div>

      <div className="sys-metrics-rate" role="group" aria-label="Intervalo de refresco de métricas">
        {INTERVAL_OPTIONS.map((sec) => (
          <button
            key={sec}
            type="button"
            className={intervalSec === sec ? "sys-rate-btn active" : "sys-rate-btn"}
            onClick={() => updatePref("sysMetricsIntervalSec", sec)}
            title={`Actualizar métricas del servidor cada ${sec}s`}
            aria-pressed={intervalSec === sec}
          >
            {sec}s
          </button>
        ))}
      </div>
    </div>
  );
};
