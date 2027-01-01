import React from "react";
import {
  Compass,
  Loader2,
  Play,
  RefreshCw,
  Sparkles,
  X,
} from "lucide-react";
import {
  DiscoverAdvisorBriefingResponse,
  RecommendationCardItem,
} from "../../types";

interface DiscoverAdvisorPanelProps {
  briefing: DiscoverAdvisorBriefingResponse | null;
  loading: boolean;
  error: string | null;
  itemsByKey: Map<string, RecommendationCardItem>;
  onRegenerate: () => void;
  onClose: () => void;
  onOpenCard: (item: RecommendationCardItem) => void;
  onPlayCard: (item: RecommendationCardItem) => void;
}

export const DiscoverAdvisorPanel: React.FC<DiscoverAdvisorPanelProps> = ({
  briefing,
  loading,
  error,
  itemsByKey,
  onRegenerate,
  onClose,
  onOpenCard,
  onPlayCard,
}) => {
  if (!loading && !error && !briefing) return null;

  const renderPickCard = (
    pick: { entity_key: string; label: string; pitch: string },
    isSpotlight: boolean
  ) => {
    const matched = itemsByKey.get(pick.entity_key);
    return (
      <div
        key={`${isSpotlight ? "spot" : "pick"}-${pick.entity_key}`}
        className={`discover-advisor-pick ${isSpotlight ? "is-spotlight" : ""}`}
      >
        <div className="discover-advisor-pick-top">
          <div className="discover-advisor-pick-title">
            {isSpotlight && (
              <span className="discover-advisor-spot-tag">Joya destacada</span>
            )}
            <strong>{pick.label}</strong>
          </div>
          {matched && (
            <div className="discover-advisor-pick-actions">
              <button
                type="button"
                className="discover-icon-btn"
                onClick={() => onPlayCard(matched)}
                title={
                  matched.scope === "local"
                    ? "Reproducir ahora"
                    : "Escuchar preview de 30s"
                }
              >
                <Play size={12} />
              </button>
              <button
                type="button"
                className="discover-icon-btn"
                onClick={() => onOpenCard(matched)}
                title="Abrir detalle"
              >
                <Compass size={12} />
              </button>
            </div>
          )}
        </div>
        <p className="discover-advisor-pick-pitch">{pick.pitch}</p>
      </div>
    );
  };

  return (
    <section className="discover-advisor-briefing" aria-live="polite">
      <div className="discover-advisor-briefing-head">
        <div className="discover-advisor-briefing-title-wrap">
          <span className="discover-advisor-badge">
            <Sparkles size={13} />
            <span>Asesor IA Bajo Demanda</span>
          </span>
          {briefing && (
            <h3 className="discover-advisor-title">{briefing.title}</h3>
          )}
        </div>
        <div className="discover-advisor-head-actions">
          {briefing && (
            <span className="discover-advisor-meta">
              {briefing.model_used} · {Math.round(briefing.latency_ms)} ms
              {briefing.cached ? " · caché" : ""}
            </span>
          )}
          <button
            type="button"
            className="disc-btn disc-btn-sm"
            onClick={onRegenerate}
            disabled={loading}
            title="Regenerar briefing con LM Studio"
          >
            <RefreshCw size={12} className={loading ? "animate-spin" : ""} />
            <span>{loading ? "Pensando..." : "Regenerar"}</span>
          </button>
          <button
            type="button"
            className="discover-icon-btn"
            onClick={onClose}
            title="Cerrar briefing"
          >
            <X size={13} />
          </button>
        </div>
      </div>

      {loading && !briefing ? (
        <div className="discover-advisor-loading">
          <Loader2 size={18} className="animate-spin text-purple-400" />
          <span>
            Consultando LM Studio con tus 5★ de Plex, historial reciente de Last.fm y afinidad MERT/CLAP...
          </span>
        </div>
      ) : error ? (
        <div className="discover-advisor-error">{error}</div>
      ) : briefing ? (
        <div className="discover-advisor-body">
          {briefing.taste_pulse && (
            <p className="discover-advisor-pulse">{briefing.taste_pulse}</p>
          )}
          {briefing.forgotten_spotlight && (
            <div style={{ marginBottom: "0.55rem" }}>
              {renderPickCard(briefing.forgotten_spotlight, true)}
            </div>
          )}
          {briefing.top_picks.length > 0 && (
            <div className="discover-advisor-picks-grid">
              {briefing.top_picks.map((pk) => renderPickCard(pk, false))}
            </div>
          )}
        </div>
      ) : null}
    </section>
  );
};
