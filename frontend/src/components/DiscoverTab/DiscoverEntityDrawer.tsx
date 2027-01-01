import React from "react";
import {
  BookmarkPlus,
  Check,
  Disc3,
  ExternalLink,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  Sparkles,
  X,
} from "lucide-react";
import {
  DiscoverAdvisorExplainResponse,
  RecommendationCardItem,
  RecommendationEntityDetailResponse,
  RecommendationEntityTrackItem,
} from "../../types";
import { PlexStarRating } from "../common/PlexStarRating";
import { TrackArtwork } from "../common/TrackArtwork";
import { BackdropArt } from "../LyricsTab/macroThemeVisuals";

export interface PlayableQueueTrack {
  queueKey: string;
  scope: "local" | "external";
  artist: string;
  title: string;
  album: string;
  durationSec: number;
  localTrackId?: number | null;
  artworkTrackId?: number | null;
  coverUrl?: string;
  previewUrl?: string;
  userRating?: number;
  externalLinks?: Record<string, string>;
}

interface DiscoverEntityDrawerProps {
  card: RecommendationCardItem | null;
  detail: RecommendationEntityDetailResponse | null;
  loading: boolean;
  activeQueueKey: string | null;
  isPlaying: boolean;
  onClose: () => void;
  onPlayTrack: (item: PlayableQueueTrack, fullQueue?: PlayableQueueTrack[]) => void;
  onAddToWishlist: (
    entityType: "track" | "album" | "artist",
    artist: string,
    title: string,
    album: string,
    coverUrl: string
  ) => void;
  wishlistedKeys: Set<string>;
  advisorExplain?: DiscoverAdvisorExplainResponse | null;
  advisorLoading?: boolean;
  advisorError?: string | null;
  onRequestExplain?: (card: RecommendationCardItem, forceRefresh?: boolean) => void;
}

function formatDuration(sec?: number | null): string {
  const s = Math.max(0, Math.round(Number(sec || 0)));
  if (!s) return "--:--";
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem < 10 ? "0" : ""}${rem}`;
}

export const DiscoverEntityDrawer: React.FC<DiscoverEntityDrawerProps> = ({
  card,
  detail,
  loading,
  activeQueueKey,
  isPlaying,
  onClose,
  onPlayTrack,
  onAddToWishlist,
  wishlistedKeys,
  advisorExplain = null,
  advisorLoading = false,
  advisorError = null,
  onRequestExplain,
}) => {
  if (!card) return null;

  const tracks: RecommendationEntityTrackItem[] = detail?.tracks || [];
  const coverUrl = detail?.cover_url || card.cover_url || "";
  const artworkTid = detail?.artwork_track_id ?? card.artwork_track_id ?? null;
  const links = detail?.external_links || card.external_links || {};

  const buildQueueItem = (tr: RecommendationEntityTrackItem, idx: number): PlayableQueueTrack => {
    const isLocal = typeof tr.local_track_id === "number" && tr.local_track_id > 0;
    return {
      queueKey: isLocal
        ? `local-${tr.local_track_id}`
        : `ext-${tr.artist}-${tr.title}-${idx}`,
      scope: isLocal ? "local" : "external",
      artist: tr.artist || card.artist,
      title: tr.title,
      album: tr.album || detail?.album || card.album,
      durationSec: tr.duration_sec || (isLocal ? 0 : 30),
      localTrackId: tr.local_track_id,
      artworkTrackId: isLocal ? tr.local_track_id : artworkTid,
      coverUrl,
      previewUrl: tr.preview_url,
      userRating: tr.user_rating,
      externalLinks: links,
    };
  };

  const fullPlayableQueue = tracks
    .map((t, i) => buildQueueItem(t, i))
    .filter((q) => q.scope === "local" || Boolean(q.previewUrl) || Boolean(q.title));

  const allLocalIds = tracks
    .map((t) => t.local_track_id)
    .filter((id): id is number => typeof id === "number" && id > 0);

  return (
    <div className="discover-drawer-backdrop" onClick={onClose}>
      <aside className="discover-drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="discover-drawer-header">
          <div className="dts-bg-layer">
            {artworkTid ? (
              <BackdropArt trackId={artworkTid} className="dts-bg-art" />
            ) : coverUrl ? (
              <img src={coverUrl} alt="" aria-hidden="true" className="dts-bg-art" />
            ) : null}
            <div className="dts-bg-scrim dts-hero-scrim" />
          </div>
          <div className="dts-accent-bar" />

          <div className="discover-drawer-cover">
            {artworkTid ? (
              <TrackArtwork
                trackId={artworkTid}
                size="md"
                pixelSize={96}
                alt={`${card.artist} - ${
                  card.entity_type === "track"
                    ? card.title || card.album
                    : card.album || card.title
                }`}
              />
            ) : coverUrl ? (
              <img
                src={coverUrl}
                alt={
                  card.entity_type === "track"
                    ? card.title || card.album || card.artist
                    : card.album || card.artist
                }
              />
            ) : (
              <Disc3 size={38} className="text-slate-500" />
            )}
          </div>

          <div style={{ flex: 1, minWidth: 0 }}>
            <div style={{ display: "flex", justifyContent: "space-between", gap: "0.5rem" }}>
              <span className="discover-kpi-pill">
                {card.scope === "local" ? "En tu biblioteca" : "Fuera de tu biblioteca"} ·{" "}
                {card.entity_type === "album"
                  ? "Álbum"
                  : card.entity_type === "track"
                  ? "Pista"
                  : "Artista"}
              </span>
              <button
                type="button"
                className="discover-icon-btn"
                onClick={onClose}
                title="Cerrar panel"
              >
                <X size={15} />
              </button>
            </div>

            <h3 style={{ fontSize: "1.08rem", fontWeight: 700, marginTop: "0.35rem" }}>
              {card.entity_type === "album"
                ? card.album || card.title
                : card.entity_type === "track"
                ? card.title || card.album || card.artist
                : card.artist}
            </h3>
            <p style={{ fontSize: "0.83rem", color: "var(--text-muted)", marginTop: "0.1rem" }}>
              {card.artist}
              {card.entity_type === "track" && (detail?.album || card.album)
                ? ` · ${detail?.album || card.album}`
                : ""}
              {detail?.year || card.year ? ` · ${detail?.year || card.year}` : ""}
              {tracks.length > 0
                ? ` · ${tracks.length} ${tracks.length === 1 ? "pista" : "pistas"}`
                : ""}
            </p>

            <div
              style={{
                display: "flex",
                gap: "0.45rem",
                flexWrap: "wrap",
                marginTop: "0.65rem",
              }}
            >
              {fullPlayableQueue.length > 0 && (
                <button
                  type="button"
                  className="disc-btn disc-btn-primary disc-btn-sm"
                  onClick={() => onPlayTrack(fullPlayableQueue[0], fullPlayableQueue)}
                >
                  <Play size={13} />
                  <span>
                    {card.entity_type === "track"
                      ? card.scope === "local"
                        ? "Reproducir pista"
                        : "Escuchar preview (30s)"
                      : card.scope === "local"
                      ? "Reproducir selección"
                      : "Escuchar previews (30s)"}
                  </span>
                </button>
              )}

              {card.scope === "external" && (
                <button
                  type="button"
                  className={`discover-icon-btn ${
                    wishlistedKeys.has(card.entity_key) ? "is-wishlisted" : ""
                  }`}
                  onClick={() =>
                    onAddToWishlist(
                      card.entity_type,
                      card.artist,
                      card.title,
                      card.album,
                      coverUrl
                    )
                  }
                >
                  {wishlistedKeys.has(card.entity_key) ? (
                    <>
                      <Check size={13} />
                      <span>En Wishlist</span>
                    </>
                  ) : (
                    <>
                      <BookmarkPlus size={13} />
                      <span>+ Wishlist</span>
                    </>
                  )}
                </button>
              )}

              {onRequestExplain && (
                <button
                  type="button"
                  className="disc-btn disc-btn-purple disc-btn-sm"
                  disabled={advisorLoading}
                  onClick={() => onRequestExplain(card, Boolean(advisorExplain))}
                  title="Consultar al asesor IA de LM Studio por qué te encaja"
                >
                  {advisorLoading ? (
                    <Loader2 size={13} className="animate-spin" />
                  ) : advisorExplain ? (
                    <RefreshCw size={13} />
                  ) : (
                    <Sparkles size={13} />
                  )}
                  <span>
                    {advisorLoading
                      ? "Consultando IA..."
                      : advisorExplain
                      ? "Regenerar explicación"
                      : "¿Por qué me encaja? (IA)"}
                  </span>
                </button>
              )}
            </div>

            {Object.keys(links).length > 0 && (
              <div className="discover-store-links" style={{ marginTop: "0.55rem" }}>
                {links.bandcamp && (
                  <a
                    href={links.bandcamp}
                    target="_blank"
                    rel="noreferrer"
                    className="discover-store-pill lossless"
                  >
                    Bandcamp FLAC <ExternalLink size={10} />
                  </a>
                )}
                {links.qobuz_store && (
                  <a
                    href={links.qobuz_store}
                    target="_blank"
                    rel="noreferrer"
                    className="discover-store-pill lossless"
                  >
                    Qobuz Store <ExternalLink size={10} />
                  </a>
                )}
                {links.sevendigital && (
                  <a
                    href={links.sevendigital}
                    target="_blank"
                    rel="noreferrer"
                    className="discover-store-pill lossless"
                  >
                    7digital <ExternalLink size={10} />
                  </a>
                )}
                {links.deezer && (
                  <a
                    href={links.deezer}
                    target="_blank"
                    rel="noreferrer"
                    className="discover-store-pill"
                  >
                    Deezer
                  </a>
                )}
                {links.tidal && (
                  <a
                    href={links.tidal}
                    target="_blank"
                    rel="noreferrer"
                    className="discover-store-pill"
                  >
                    Tidal
                  </a>
                )}
                {links.youtube_music && (
                  <a
                    href={links.youtube_music}
                    target="_blank"
                    rel="noreferrer"
                    className="discover-store-pill"
                  >
                    YT Music
                  </a>
                )}
              </div>
            )}
          </div>
        </div>

        <div className="discover-drawer-body">
          {(advisorLoading || advisorError || advisorExplain) && (
            <div className="discover-card-advisor-box" style={{ marginBottom: "0.75rem" }}>
              <div className="discover-card-advisor-head">
                <span className="discover-card-advisor-headline">
                  {advisorLoading
                    ? "Consultando asesor LM Studio..."
                    : advisorExplain?.headline || "Asesor IA"}
                </span>
                {advisorExplain && (
                  <span className="discover-advisor-meta">
                    {advisorExplain.model_used} · {Math.round(advisorExplain.latency_ms)} ms
                  </span>
                )}
              </div>
              {advisorError ? (
                <div className="discover-advisor-error">{advisorError}</div>
              ) : advisorExplain ? (
                <>
                  <p className="discover-card-advisor-text">{advisorExplain.explanation}</p>
                  {advisorExplain.connection_points.length > 0 && (
                    <div className="discover-card-advisor-chips">
                      {advisorExplain.connection_points.map((pt) => (
                        <span key={pt} className="discover-card-advisor-chip">
                          {pt}
                        </span>
                      ))}
                    </div>
                  )}
                  {advisorExplain.listening_tip && (
                    <p className="discover-card-advisor-tip">
                      💡 {advisorExplain.listening_tip}
                    </p>
                  )}
                </>
              ) : null}
            </div>
          )}

          {loading ? (
            <div className="discover-empty-state">
              <Loader2 size={24} className="animate-spin text-sky-400" />
              <span>Resolviendo tracklist y previews oficiales...</span>
            </div>
          ) : tracks.length === 0 ? (
            <div className="discover-empty-state">
              <span>
                No se encontraron pistas detalladas en las APIs públicas. Usa los enlaces superiores
                para abrir el lanzamiento completo.
              </span>
            </div>
          ) : (
            tracks.map((tr, idx) => {
              const qItem = buildQueueItem(tr, idx);
              const active = activeQueueKey === qItem.queueKey;
              const hasLocal = typeof tr.local_track_id === "number" && tr.local_track_id > 0;
              return (
                <div
                  key={qItem.queueKey}
                  className={`discover-track-row ${active ? "is-active" : ""}`}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", minWidth: 0, flex: 1 }}>
                    <button
                      type="button"
                      className="discover-icon-btn"
                      onClick={() => onPlayTrack(qItem, fullPlayableQueue)}
                      title={hasLocal ? "Reproducir archivo local completo" : "Escuchar preview oficial 30s"}
                    >
                      {active && isPlaying ? <Pause size={13} /> : <Play size={13} />}
                    </button>

                    <span style={{ fontSize: "0.73rem", color: "var(--text-muted)", width: "22px" }}>
                      {tr.track_number || idx + 1}.
                    </span>

                    <div style={{ minWidth: 0, flex: 1 }}>
                      <div
                        style={{
                          fontSize: "0.82rem",
                          fontWeight: 600,
                          whiteSpace: "nowrap",
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                        }}
                      >
                        {tr.title}
                      </div>
                      <div style={{ fontSize: "0.71rem", color: "var(--text-muted)" }}>
                        {hasLocal ? (
                          <span style={{ color: tr.user_play_count === 0 ? "#38bdf8" : "#10b981" }}>
                            {tr.user_play_count === 0
                              ? "Sin escuchar en tu librería (0)"
                              : `En librería (${tr.user_play_count} escuchas)`}
                          </span>
                        ) : tr.preview_url ? (
                          "Preview oficial 30s disponible"
                        ) : (
                          "Consultar preview bajo demanda"
                        )}
                        {tr.album && (card.entity_type === "artist" || card.entity_type === "track")
                          ? ` · ${tr.album}`
                          : ""}
                      </div>
                    </div>
                  </div>

                  <div style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                    <span style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                      {formatDuration(tr.duration_sec)}
                    </span>

                    {hasLocal && tr.local_track_id ? (
                      <PlexStarRating
                        trackId={tr.local_track_id}
                        rating={tr.user_rating}
                        size="sm"
                        showValue={false}
                      />
                    ) : (
                      <button
                        type="button"
                        className="discover-icon-btn"
                        title="Añadir esta canción a Wishlist"
                        onClick={() =>
                          onAddToWishlist(
                            "track",
                            tr.artist || card.artist,
                            tr.title,
                            tr.album || card.album,
                            coverUrl
                          )
                        }
                      >
                        <BookmarkPlus size={12} />
                      </button>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
};
