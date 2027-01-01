import React, { useMemo } from "react";
import {
  analyzeAvailableMetrics,
  composeMetricKey,
  decomposeMetricKey,
  METRIC_CATEGORIES,
} from "../../utils/scaling";

export interface AxisMetricControlProps {
  label?: React.ReactNode;
  value: string;
  onChange: (fullKey: string) => void;
  availableMetrics: string[];
  disabled?: boolean;
  className?: string;
}

export const AxisMetricControl: React.FC<AxisMetricControlProps> = ({
  label,
  value,
  onChange,
  availableMetrics,
  disabled = false,
  className = "",
}) => {
  const metricsMap = useMemo(
    () => analyzeAvailableMetrics(availableMetrics),
    [availableMetrics]
  );

  const { baseKey, statKey } = useMemo(
    () => decomposeMetricKey(value),
    [value]
  );

  const currentInfo = metricsMap.get(baseKey);
  const availableStats = currentInfo?.availableStats || [];

  const handleBaseChange = (newBaseKey: string) => {
    const targetInfo = metricsMap.get(newBaseKey);
    if (!targetInfo) return;

    if (targetInfo.availableStats.length === 0) {
      onChange(targetInfo.defaultFullKey);
    } else {
      // Si la nueva métrica soporta la misma estadística que teníamos seleccionada, la preservamos
      const hasSameStat = statKey && targetInfo.availableStats.some((s) => s.id === statKey);
      const chosenStat = hasSameStat ? statKey : targetInfo.availableStats[0].id;
      const newFullKey = composeMetricKey(newBaseKey, chosenStat, availableMetrics);
      onChange(newFullKey);
    }
  };

  const handleStatChange = (newStatKey: string) => {
    const newFullKey = composeMetricKey(baseKey, newStatKey, availableMetrics);
    onChange(newFullKey);
  };

  // Agrupar las métricas base según categorías musicales/acústicas
  const categorized = useMemo(() => {
    const usedKeys = new Set<string>();
    const groups: { label: string; items: { baseKey: string; label: string }[] }[] = [];

    for (const cat of METRIC_CATEGORIES) {
      const items: { baseKey: string; label: string }[] = [];
      for (const k of cat.keys) {
        if (metricsMap.has(k)) {
          items.push({ baseKey: k, label: metricsMap.get(k)!.label });
          usedKeys.add(k);
        }
      }
      if (items.length > 0) {
        groups.push({ label: cat.label, items });
      }
    }

    // Cualquier métrica base no categorizada
    const remaining: { baseKey: string; label: string }[] = [];
    for (const [k, info] of metricsMap.entries()) {
      if (!usedKeys.has(k)) {
        remaining.push({ baseKey: k, label: info.label });
      }
    }
    if (remaining.length > 0) {
      groups.push({ label: "⚙️ Otras Métricas", items: remaining });
    }

    return groups;
  }, [metricsMap]);

  // Si la métrica actual ya no está en la lista (por haber sido excluida), fallback a la primera válida
  const effectiveBaseKey = currentInfo
    ? baseKey
    : (categorized[0]?.items[0]?.baseKey || baseKey);

  return (
    <div className={`axis-metric-control ${className}`}>
      {label && <label className="ctrl-label">{label}</label>}
      <div className="axis-control-pair">
        {/* Selector de Métrica Base limpia */}
        <select
          className="ctrl-select ctrl-select-base"
          value={effectiveBaseKey}
          onChange={(e) => handleBaseChange(e.target.value)}
          disabled={disabled}
        >
          {categorized.map((group) => (
            <optgroup key={group.label} label={group.label}>
              {group.items.map((item) => (
                <option key={item.baseKey} value={item.baseKey}>
                  {item.label}
                </option>
              ))}
            </optgroup>
          ))}
        </select>

        {/* Píldora de Agregación Estadística (Media, Mediana, Std, P10, P90) */}
        {availableStats.length > 0 && (
          <select
            className="ctrl-select ctrl-select-stat"
            value={statKey || availableStats[0].id}
            onChange={(e) => handleStatChange(e.target.value)}
            disabled={disabled}
            title="Agregación estadística temporal individual para este eje"
          >
            {availableStats.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>
        )}
      </div>
    </div>
  );
};
