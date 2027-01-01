import React, { useEffect, useState } from "react";
import { apiClient } from "../../api/client";
import { CANONICAL_LYRIC_THEMES } from "../../types";

export function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export function hexToRgba(hex: string, alpha: number): string {
  const clean = (hex || "").trim().replace("#", "");
  if (/^[0-9a-fA-F]{6}$/.test(clean)) {
    const r = parseInt(clean.slice(0, 2), 16);
    const g = parseInt(clean.slice(2, 4), 16);
    const b = parseInt(clean.slice(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  if (/^[0-9a-fA-F]{3}$/.test(clean)) {
    const r = parseInt(clean[0] + clean[0], 16);
    const g = parseInt(clean[1] + clean[1], 16);
    const b = parseInt(clean[2] + clean[2], 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  return `rgba(56, 189, 248, ${alpha})`;
}

/** Resuelve el color hexadecimal canónico del macro-tema a partir del hex o su ID. */
export function resolveMacroThemeColor(
  colorHex?: string | null,
  macroThemeId?: number | null
): string | null {
  const trimmed = (colorHex || "").trim();
  if (/^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/.test(trimmed)) {
    return trimmed.startsWith("#") ? trimmed : `#${trimmed}`;
  }
  if (macroThemeId != null) {
    return CANONICAL_LYRIC_THEMES.find((t) => t.id === macroThemeId)?.color_hex ?? null;
  }
  return null;
}

/** Genera las variables CSS de identidad cromática para tarjetas, buscador y modal de letra. */
export function getMacroThemeCssVars(
  accentColor: string | null
): React.CSSProperties | undefined {
  if (!accentColor) return undefined;
  return {
    "--mts-accent": accentColor,
    "--mts-border": hexToRgba(accentColor, 0.28),
    "--mts-border-strong": hexToRgba(accentColor, 0.52),
    "--mts-border-hover": hexToRgba(accentColor, 0.62),
    "--mts-art-border": hexToRgba(accentColor, 0.6),
    "--mts-pill-bg": hexToRgba(accentColor, 0.11),
    "--mts-pill-border": hexToRgba(accentColor, 0.34),
    "--mts-pill-bg-hover": hexToRgba(accentColor, 0.2),
    "--mts-badge-bg": hexToRgba(accentColor, 0.15),
    "--mts-badge-border": hexToRgba(accentColor, 0.52),
    "--mts-glow-soft": hexToRgba(accentColor, 0.12),
    "--mts-glow-med": hexToRgba(accentColor, 0.22),
    "--mts-glow-modal": hexToRgba(accentColor, 0.26),
    "--mts-quote-border": hexToRgba(accentColor, 0.45),
    "--mts-divider": hexToRgba(accentColor, 0.24),
  } as React.CSSProperties;
}

export function describeValence(v: number): { label: string; color: string } {
  if (v <= -0.55) return { label: "Muy oscuro", color: "#818cf8" };
  if (v <= -0.15) return { label: "Melancólico", color: "#60a5fa" };
  if (v < 0.15) return { label: "Equilibrado", color: "#94a3b8" };
  if (v < 0.55) return { label: "Cálido", color: "#34d399" };
  return { label: "Luminoso", color: "#fbbf24" };
}

/** Medidor bipolar visual de valencia emocional (-1 oscuro a +1 luminoso). */
export const ValenceMeter: React.FC<{ value: number }> = ({ value }) => {
  const safeVal = Number.isFinite(value) ? clamp(value, -1, 1) : 0;
  const posPct = clamp(((safeVal + 1) / 2) * 100, 4, 96);
  const meta = describeValence(safeVal);
  const signed = `${safeVal >= 0 ? "+" : ""}${safeVal.toFixed(2)}`;

  return (
    <div
      className="mts-valence-meter"
      title={`Valencia emocional media: ${signed} (${meta.label})`}
    >
      <div className="mts-valence-track">
        <span className="mts-valence-zero" />
        <span
          className="mts-valence-marker"
          style={{
            left: `${posPct}%`,
            backgroundColor: meta.color,
            boxShadow: `0 0 8px ${meta.color}`,
          }}
        />
      </div>
      <div className="mts-valence-meta">
        <span className="mts-valence-lbl" style={{ color: meta.color }}>
          {meta.label}
        </span>
        <span className="mts-valence-num">{signed}</span>
      </div>
    </div>
  );
};

/** Fondo difuminado con portada real que se oculta limpiamente si falla la carga. */
export const BackdropArt: React.FC<{
  trackId?: number | null;
  size?: "sm" | "md";
  className?: string;
}> = ({ trackId, size = "sm", className = "" }) => {
  const [hidden, setHidden] = useState(false);
  useEffect(() => {
    setHidden(false);
  }, [trackId, size]);

  if (!trackId || trackId <= 0 || hidden) return null;
  return (
    <img
      src={apiClient.getTrackArtworkUrl(trackId, size, false)}
      alt=""
      aria-hidden="true"
      loading="lazy"
      decoding="async"
      className={`mts-bg-art ${className}`.trim()}
      onError={() => setHidden(true)}
    />
  );
};
