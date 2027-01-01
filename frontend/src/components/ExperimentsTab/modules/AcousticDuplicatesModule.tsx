import React, { useRef, useState } from "react";
import {
  CopyCheck,
  Crown,
  Download,
  Loader2,
  Orbit,
  Pause,
  Play,
  ScanSearch,
} from "lucide-react";
import { apiClient } from "../../../api/client";
import { usePlayerState } from "../../../context/PlayerContext";
import { DuplicateScanResponse, DuplicateTrackGroup } from "../../../types";
import { formatTimeSec } from "../../../utils/time";
import { TrackArtwork } from "../../common/TrackArtwork";

interface AcousticDuplicatesModuleProps {
  onFocusTracksInVisualizer?: (trackIds: number[], primaryTrackId?: number) => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  all: "Todos",
  exact_or_transcode: "Duplicados / Transcodes",
  live_or_acoustic: "Directos & Acústicos",
  remix_or_edit: "Remixes & Edits",
  sonic_twin: "Gemelos Sónicos",
};

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 MB";
  const gb = bytes / (1024 ** 3);
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / (1024 ** 2)).toFixed(1)} MB`;
}

export const AcousticDuplicatesModule: React.FC<AcousticDuplicatesModuleProps> = ({
  onFocusTracksInVisualizer,
}) => {
  const { activeItem, isPlaying, playItem, playQueue } = usePlayerState();
  const [space, setSpace] = useState<"clap" | "mert" | "hybrid">("clap");
  const [minSimilarity, setMinSimilarity] = useState<number>(0.94);
  const [sameArtistOnly, setSameArtistOnly] = useState<boolean>(false);
  const [categoryFilter, setCategoryFilter] = useState<string>("all");
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<DuplicateScanResponse | null>(null);
  const scanReqIdRef = useRef<number>(0);

  const runScan = async (nextCategory?: string) => {
    const reqId = ++scanReqIdRef.current;
    const cat = nextCategory ?? categoryFilter;
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.scanAcousticDuplicates({
        space,
        min_similarity: minSimilarity,
        max_groups: 150,
        same_artist_only: sameArtistOnly,
        category_filter: cat === "all" ? null : cat,
      });
      if (reqId === scanReqIdRef.current) {
        setData(res);
      }
    } catch (err: unknown) {
      if (reqId === scanReqIdRef.current) {
        setError(err instanceof Error ? err.message : "No se pudo completar el escaneo de duplicados.");
      }
    } finally {
      if (reqId === scanReqIdRef.current) {
        setLoading(false);
      }
    }
  };

  const handleExportGroupM3u = async (group: DuplicateTrackGroup) => {
    try {
      const ids = group.members.map((m) => m.id);
      const blob = await apiClient.exportRecommendationsM3u(ids, `duplicados_${group.group_id}`);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${group.group_id}.m3u8`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch {
      // ignorar fallo de descarga
    }
  };

  return (
    <div className="experiments-stage">
      <section className="transition-setup-card" aria-label="Configuración del auditor de duplicados">
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: "0.9rem",
            justifyContent: "space-between",
          }}
        >
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "0.85rem" }}>
            <label style={{ display: "flex", alignItems: "center", gap: "0.4rem", fontSize: "0.8rem" }}>
              <span>Espacio:</span>
              <select
                value={space}
                onChange={(e) => setSpace(e.target.value as "clap" | "mert" | "hybrid")}
                className="ctrl-select-sm"
              >
                <option value="clap">CLAP 512D</option>
                <option value="mert">MERT 1024D</option>
                <option value="hybrid">Híbrido (CLAP + MERT)</option>
              </select>
            </label>

            <label style={{ display: "flex", alignItems: "center", gap: "0.45rem", fontSize: "0.8rem" }}>
              <span>Umbral: <strong>{(minSimilarity * 100).toFixed(1)}%</strong></span>
              <input
                type="range"
                min={0.88}
                max={0.995}
                step={0.005}
                value={minSimilarity}
                onChange={(e) => setMinSimilarity(Number(e.target.value))}
              />
            </label>

            <label className="chk-inline" style={{ fontSize: "0.8rem" }}>
              <input
                type="checkbox"
                checked={sameArtistOnly}
                onChange={(e) => setSameArtistOnly(e.target.checked)}
              />
              <span>Solo mismo artista</span>
            </label>
          </div>

          <button
            type="button"
            className="tx-primary-btn"
            onClick={() => void runScan()}
            disabled={loading}
          >
            {loading ? <Loader2 size={15} className="animate-spin" /> : <ScanSearch size={15} />}
            <span>{loading ? "Analizando biblioteca..." : "Escanear duplicados"}</span>
          </button>
        </div>

        <p style={{ margin: "0.55rem 0 0", fontSize: "0.75rem", color: "rgba(148, 163, 184, 0.85)" }}>
          Auditoría 100% solo lectura (0 MB VRAM, NumPy float32 por bloques): nunca borra archivos de disco.
        </p>
      </section>

      {error && (
        <div className="transition-error-banner" role="alert">
          {error}
        </div>
      )}

      {data && (
        <section className="transition-results-card">
          <div className="transition-summary-bar">
            <div className="transition-kpis">
              <div className="tx-kpi-pill">
                <span>Pistas escaneadas</span>
                <strong>{data.scanned_tracks.toLocaleString()}</strong>
              </div>
              <div className="tx-kpi-pill">
                <span>Grupos detectados</span>
                <strong>{data.total_groups}</strong>
              </div>
              <div className="tx-kpi-pill">
                <span>Espacio duplicado est.</span>
                <strong>{formatBytes(data.reclaimable_bytes)}</strong>
              </div>
              <div className="tx-kpi-pill">
                <span>Tiempo</span>
                <strong>{data.execution_time_ms.toFixed(0)} ms</strong>
              </div>
            </div>

            <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem" }}>
              {Object.entries(CATEGORY_LABELS).map(([key, label]) => {
                const count =
                  key === "all"
                    ? Object.values(data.category_counts || {}).reduce((a, b) => a + b, 0)
                    : data.category_counts?.[key] || 0;
                return (
                  <button
                    key={key}
                    type="button"
                    className={`tx-icon-btn ${categoryFilter === key ? "active" : ""}`}
                    onClick={() => {
                      setCategoryFilter(key);
                      void runScan(key);
                    }}
                  >
                    <span>{label} ({count})</span>
                  </button>
                );
              })}
            </div>
          </div>

          {data.groups.length === 0 ? (
            <div style={{ padding: "1.5rem", textAlign: "center", color: "rgba(148, 163, 184, 0.85)" }}>
              <CopyCheck size={28} style={{ marginBottom: "0.4rem", opacity: 0.6 }} />
              <p style={{ margin: 0 }}>Sin grupos detectados con el umbral y filtros actuales.</p>
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem", marginTop: "0.65rem" }}>
              {data.groups.map((group) => (
                <div
                  key={group.group_id}
                  style={{
                    borderRadius: "10px",
                    border: "1px solid rgba(148, 163, 184, 0.2)",
                    background: "rgba(15, 23, 42, 0.6)",
                    padding: "0.7rem",
                  }}
                >
                  <div
                    style={{
                      display: "flex",
                      flexWrap: "wrap",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "0.5rem",
                      marginBottom: "0.5rem",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                      <span className="tx-badge accent">
                        {CATEGORY_LABELS[group.relationship_type] || group.relationship_type}
                      </span>
                      <span className="tx-badge emerald">
                        {(group.max_similarity * 100).toFixed(2)}% similitud
                      </span>
                      {group.reclaimable_bytes > 0 && (
                        <span className="tx-badge amber">
                          ~{formatBytes(group.reclaimable_bytes)} duplicados
                        </span>
                      )}
                    </div>

                    <div style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
                      <button
                        type="button"
                        className="tx-icon-btn"
                        onClick={() =>
                          playQueue(
                            group.members.map((m) => ({
                              queueKey: `local-${m.id}`,
                              scope: "local" as const,
                              trackId: m.id,
                              artworkTrackId: m.id,
                              title: m.title,
                              artist: m.artist,
                              album: m.album,
                              durationSec: m.duration_sec,
                            })),
                            0
                          )
                        }
                      >
                        <Play size={12} />
                        <span>Comparar A/B</span>
                      </button>
                      {onFocusTracksInVisualizer && (
                        <button
                          type="button"
                          className="tx-icon-btn"
                          onClick={() =>
                            onFocusTracksInVisualizer(
                              group.members.map((m) => m.id),
                              group.recommended_keeper_id
                            )
                          }
                        >
                          <Orbit size={12} />
                          <span>Ver en Galaxia 3D</span>
                        </button>
                      )}
                      <button
                        type="button"
                        className="tx-icon-btn"
                        onClick={() => void handleExportGroupM3u(group)}
                      >
                        <Download size={12} />
                        <span>.m3u8</span>
                      </button>
                    </div>
                  </div>

                  <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
                    {group.members.map((m) => {
                      const isThisPlaying =
                        activeItem?.scope === "local" && activeItem.trackId === m.id && isPlaying;
                      return (
                        <div
                          key={m.id}
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: "0.6rem",
                            padding: "0.38rem 0.5rem",
                            borderRadius: "8px",
                            background: m.is_keeper
                              ? "rgba(16, 185, 129, 0.1)"
                              : "rgba(30, 41, 59, 0.45)",
                            border: m.is_keeper
                              ? "1px solid rgba(16, 185, 129, 0.35)"
                              : "1px solid transparent",
                          }}
                        >
                          <TrackArtwork trackId={m.id} size="sm" pixelSize={36} />
                          <div style={{ flex: 1, minWidth: 0 }}>
                            <div style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
                              {m.is_keeper && (
                                <span
                                  className="tx-badge emerald"
                                  style={{ display: "inline-flex", alignItems: "center", gap: "0.2rem" }}
                                >
                                  <Crown size={11} /> Keeper
                                </span>
                              )}
                              <strong style={{ fontSize: "0.82rem", color: "#f8fafc" }}>
                                {m.title}
                              </strong>
                              <span style={{ fontSize: "0.76rem", color: "rgba(148, 163, 184, 0.85)" }}>
                                — {m.artist}
                              </span>
                            </div>
                            <div style={{ fontSize: "0.71rem", color: "rgba(148, 163, 184, 0.85)", marginTop: "0.1rem" }}>
                              {m.format.toUpperCase()}
                              {m.bit_depth ? ` ${m.bit_depth}-bit` : ""}
                              {m.sample_rate ? ` ${(m.sample_rate / 1000).toFixed(1)}kHz` : ""}
                              {m.bitrate_kbps ? ` · ${m.bitrate_kbps} kbps` : ""}
                              {` · ${formatBytes(m.file_size_bytes)}`}
                              {` · ${formatTimeSec(m.duration_sec)}`}
                              {!m.is_keeper ? ` · ${(m.similarity * 100).toFixed(2)}% sim` : ""}
                            </div>
                          </div>
                          <button
                            type="button"
                            className="tx-icon-btn"
                            onClick={() =>
                              playItem({
                                queueKey: `local-${m.id}`,
                                scope: "local",
                                trackId: m.id,
                                artworkTrackId: m.id,
                                title: m.title,
                                artist: m.artist,
                                album: m.album,
                                durationSec: m.duration_sec,
                              })
                            }
                            aria-label={`Reproducir ${m.title}`}
                          >
                            {isThisPlaying ? <Pause size={13} /> : <Play size={13} />}
                          </button>
                        </div>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
};
