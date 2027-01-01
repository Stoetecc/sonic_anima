import React, { useEffect, useRef, useState } from "react";
import ReactDOM from "react-dom";
import { Disc3, Music, X } from "lucide-react";
import { apiClient } from "../../api/client";

export interface TrackArtworkProps {
  trackId: number | null | undefined;
  size?: "sm" | "md";
  pixelSize?: number;
  isDemo?: boolean;
  alt?: string;
  caption?: string;
  className?: string;
  fallbackIcon?: "music" | "disc";
  clickablePreview?: boolean;
}

export const TrackArtwork: React.FC<TrackArtworkProps> = ({
  trackId,
  size = "sm",
  pixelSize = 40,
  isDemo = false,
  alt = "Carátula del álbum",
  caption,
  className = "",
  fallbackIcon = "music",
  clickablePreview = false,
}) => {
  const [loaded, setLoaded] = useState<boolean>(false);
  const [failed, setFailed] = useState<boolean>(false);
  const [lightboxOpen, setLightboxOpen] = useState<boolean>(false);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const canFetch = !isDemo && typeof trackId === "number" && trackId > 0;
  const artworkUrl = canFetch ? apiClient.getTrackArtworkUrl(trackId, size, false) : "";
  const previewMdUrl = canFetch ? apiClient.getTrackArtworkUrl(trackId, "md", false) : "";

  useEffect(() => {
    setLoaded(false);
    setFailed(false);
    setLightboxOpen(false);
  }, [trackId, size, isDemo]);

  useEffect(() => {
    const imgEl = imgRef.current;
    if (!canFetch || !imgEl) return;
    if (imgEl.complete) {
      if (imgEl.naturalWidth > 0) {
        setLoaded(true);
      } else {
        setFailed(true);
      }
    }
  }, [canFetch, artworkUrl]);

  useEffect(() => {
    if (!lightboxOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setLightboxOpen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [lightboxOpen]);

  const iconSize = Math.max(14, Math.round(pixelSize * 0.44));
  const isClickable = Boolean(clickablePreview && canFetch && loaded && !failed);

  const handleOpenPreview = (e: React.SyntheticEvent) => {
    if (!isClickable) return;
    e.stopPropagation();
    setLightboxOpen(true);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!isClickable) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      e.stopPropagation();
      setLightboxOpen(true);
    }
  };

  return (
    <>
      <div
        className={`track-artwork-box ${isClickable ? "track-artwork-clickable" : ""} ${
          loaded && !failed ? "is-loaded" : ""
        } ${className}`.trim()}
        style={{
          width: `${pixelSize}px`,
          height: `${pixelSize}px`,
        }}
        role={isClickable ? "button" : undefined}
        tabIndex={isClickable ? 0 : undefined}
        title={isClickable ? "Ver preview ampliada (máx. 320 px)" : alt}
        aria-label={isClickable ? `Ampliar carátula: ${alt}` : undefined}
        onClick={isClickable ? handleOpenPreview : undefined}
        onKeyDown={isClickable ? handleKeyDown : undefined}
      >
        <span className="track-artwork-fallback" aria-hidden="true">
          {fallbackIcon === "disc" ? (
            <Disc3 size={iconSize} />
          ) : (
            <Music size={iconSize} />
          )}
        </span>

        {canFetch && !failed && (
          <img
            key={`${trackId}-${size}`}
            ref={imgRef}
            src={artworkUrl}
            alt={alt}
            loading="lazy"
            decoding="async"
            className={`track-artwork-img ${loaded ? "visible" : ""}`}
            onLoad={(e) => {
              if (e.currentTarget.naturalWidth > 0) {
                setLoaded(true);
              } else {
                setFailed(true);
              }
            }}
            onError={() => {
              setLoaded(false);
              setFailed(true);
            }}
          />
        )}
      </div>

      {lightboxOpen &&
        canFetch &&
        typeof document !== "undefined" &&
        ReactDOM.createPortal(
          <div
            className="track-artwork-lightbox-backdrop"
            onClick={() => setLightboxOpen(false)}
          >
            <div
              className="track-artwork-lightbox-card"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="track-artwork-lightbox-head">
                <span className="track-artwork-lightbox-badge">
                  Preview WebP · máx. 320 px
                </span>
                <div
                  role="button"
                  tabIndex={0}
                  className="track-artwork-lightbox-close"
                  title="Cerrar preview (Esc)"
                  onClick={() => setLightboxOpen(false)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      setLightboxOpen(false);
                    }
                  }}
                >
                  <X size={16} />
                </div>
              </div>
              <img
                src={previewMdUrl}
                alt={alt}
                className="track-artwork-lightbox-img"
              />
              {(caption || alt) && (
                <div className="track-artwork-lightbox-caption">{caption || alt}</div>
              )}
            </div>
          </div>,
          document.body
        )}
    </>
  );
};
