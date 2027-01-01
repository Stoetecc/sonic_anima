import React, { useEffect, useState } from "react";
import { Loader2, Star, X } from "lucide-react";
import { apiClient } from "../../api/client";
import { TrackRatingUpdateResponse } from "../../types";

interface PlexStarRatingProps {
  trackId: number;
  rating?: number | null;
  size?: "sm" | "md";
  disabled?: boolean;
  showValue?: boolean;
  showSyncHint?: boolean;
  onRated?: (trackId: number, newRating: number, response: TrackRatingUpdateResponse) => void;
}

export const PlexStarRating: React.FC<PlexStarRatingProps> = ({
  trackId,
  rating = 0,
  size = "sm",
  disabled = false,
  showValue = true,
  showSyncHint = false,
  onRated,
}) => {
  const numericRating = Math.max(0, Math.min(5, Number(rating || 0)));
  const [hoverStar, setHoverStar] = useState<number | null>(null);
  const [optimisticRating, setOptimisticRating] = useState<number>(numericRating);
  const [saving, setSaving] = useState<boolean>(false);
  const [statusInfo, setStatusInfo] = useState<{
    text: string;
    synced: boolean;
    isError?: boolean;
  } | null>(null);

  useEffect(() => {
    setOptimisticRating(numericRating);
  }, [numericRating, trackId]);

  useEffect(() => {
    setStatusInfo(null);
    setHoverStar(null);
  }, [trackId]);

  const activeRating = hoverStar !== null ? hoverStar : optimisticRating;

  const handleRate = async (e: React.MouseEvent, targetStar: number) => {
    e.stopPropagation();
    if (disabled || saving) return;

    const nextRating =
      targetStar > 0 && Math.abs(optimisticRating - targetStar) < 0.05 ? 0 : targetStar;
    const prevRating = optimisticRating;

    setOptimisticRating(nextRating);
    setSaving(true);
    setStatusInfo(null);

    try {
      const res = await apiClient.setTrackRating(trackId, nextRating);
      setOptimisticRating(res.user_rating);
      setStatusInfo({
        text: res.message || (res.plex_synced ? "Sincronizado con Plex" : "Guardado en local"),
        synced: res.plex_synced,
      });
      onRated?.(trackId, res.user_rating, res);
    } catch (err) {
      setOptimisticRating(prevRating);
      setStatusInfo({
        text: err instanceof Error ? err.message : "Error al guardar valoración",
        synced: false,
        isError: true,
      });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      className={`plex-star-rater size-${size}${saving ? " is-saving" : ""}${disabled ? " is-disabled" : ""}`}
      onMouseLeave={() => setHoverStar(null)}
      onClick={(e) => e.stopPropagation()}
      title={
        statusInfo?.text ||
        (optimisticRating > 0
          ? `Valoración Plex: ${optimisticRating.toFixed(1)}★ (clic en una estrella para cambiar o en la actual para quitar)`
          : "Valorar pista en Plex (1 a 5 estrellas)")
      }
    >
      <div className="plex-stars-row" role="group" aria-label="Valoración Plex en estrellas">
        {[1, 2, 3, 4, 5].map((starVal) => {
          const isFilled = activeRating >= starVal - 0.25;
          const isHalf = !isFilled && activeRating >= starVal - 0.75;
          const isCurrentExact = Math.abs(optimisticRating - starVal) < 0.05;
          return (
            <button
              key={starVal}
              type="button"
              className={`plex-star-btn${isFilled ? " filled" : ""}${isHalf ? " half" : ""}${hoverStar !== null && starVal <= hoverStar ? " hovered" : ""}`}
              disabled={disabled || saving}
              onMouseEnter={() => !disabled && !saving && setHoverStar(starVal)}
              onClick={(e) => handleRate(e, starVal)}
              aria-label={
                isCurrentExact
                  ? `Quitar valoración de ${starVal} estrellas`
                  : `Puntuar con ${starVal} ${starVal === 1 ? "estrella" : "estrellas"} en Plex`
              }
              title={
                isCurrentExact
                  ? `Clic para quitar (${starVal}★)`
                  : `Puntuar ${starVal}★ en Plex`
              }
            >
              <Star
                size={size === "md" ? 15 : 12}
                fill={isFilled || isHalf ? "currentColor" : "none"}
                strokeWidth={2}
              />
            </button>
          );
        })}
        {optimisticRating > 0 && !disabled && !saving && (
          <button
            type="button"
            className="plex-star-clear-btn"
            onClick={(e) => handleRate(e, 0)}
            title="Quitar valoración (0★)"
            aria-label="Quitar valoración"
          >
            <X size={size === "md" ? 12 : 10} />
          </button>
        )}
      </div>

      {showValue && (
        <span className={`plex-star-value${optimisticRating > 0 ? " has-rating" : ""}`}>
          {saving ? (
            <Loader2 size={size === "md" ? 12 : 10} className="spin" />
          ) : optimisticRating > 0 ? (
            `${optimisticRating.toFixed(1)}★`
          ) : size === "md" ? (
            "Sin puntuar"
          ) : null}
        </span>
      )}

      {!showValue && saving && (
        <span className="plex-star-value" aria-label="Guardando valoración">
          <Loader2 size={size === "md" ? 12 : 10} className="spin" />
        </span>
      )}

      {showSyncHint && statusInfo && (
        <span
          className={`plex-sync-hint ${
            statusInfo.isError ? "err" : statusInfo.synced ? "synced" : "local"
          }`}
        >
          {statusInfo.text}
        </span>
      )}
    </div>
  );
};
