import React, { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Brain,
  Check,
  Pause,
  Play,
  RefreshCw,
  Square,
  Tags,
  Trash2,
} from "lucide-react";
import { apiClient } from "../../api/client";
import { usePolling } from "../../hooks/usePolling";
import { GenreTaxonomyStatusResponse } from "../../types";
import { formatLlmEndpointBadge } from "../../utils/llmEndpoints";
import { formatHms } from "../../utils/time";

export const GenreTaxonomySection: React.FC = () => {
  const [status, setStatus] = useState<GenreTaxonomyStatusResponse | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [concurrency, setConcurrency] = useState<number>(2);
  const [loading, setLoading] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [confirmClear, setConfirmClear] = useState<boolean>(false);

  const loadStatus = useCallback(async (probeLlm: boolean = false) => {
    try {
      const res = await apiClient.getGenreTaxonomyStatus(probeLlm);
      setStatus(res);
      setSelectedModel((prev) => {
        if (prev && res.available_models.includes(prev)) return prev;
        return res.model_used || res.available_models[0] || "";
      });
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : "Error cargando estado de taxonomía."
      );
    }
  }, []);

  useEffect(() => {
    void loadStatus(true);
  }, [loadStatus]);

  usePolling(
    async () => {
      await loadStatus(false);
    },
    1500,
    Boolean(status?.is_running || status?.is_paused)
  );

  const handleStart = async (force: boolean) => {
    setActionError(null);
    setLoading(true);
    try {
      const res = await apiClient.startGenreTaxonomy({
        force,
        model: selectedModel || undefined,
        concurrency,
      });
      setStatus(res);
    } catch (err) {
      setActionError(
        err instanceof Error
          ? err.message
          : "No se pudo iniciar el saneamiento de géneros en LM Studio."
      );
    } finally {
      setLoading(false);
    }
  };

  const handlePause = async () => {
    try {
      setStatus(await apiClient.pauseGenreTaxonomy());
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Error al pausar.");
    }
  };

  const handleResume = async () => {
    try {
      setStatus(await apiClient.resumeGenreTaxonomy());
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Error al reanudar.");
    }
  };

  const handleStop = async () => {
    try {
      setStatus(await apiClient.stopGenreTaxonomy());
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Error al detener.");
    }
  };

  const handleClear = async () => {
    setConfirmClear(false);
    setActionError(null);
    try {
      const summary = await apiClient.clearGenreTaxonomy();
      setStatus((prev) => (prev ? { ...prev, summary, state: "IDLE" } : prev));
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Error al limpiar la capa.");
    }
  };

  const summary = status?.summary;
  const totalAlbums = summary?.total_albums ?? 0;
  const classifiedAlbums = summary?.classified_albums ?? 0;
  const pendingAlbums = summary?.pending_albums ?? 0;
  const coveragePct =
    totalAlbums > 0 ? Math.min(100, Math.round((classifiedAlbums / totalAlbums) * 100)) : 0;
  const isBusy = Boolean(status?.is_running || status?.is_paused);

  return (
    <section
      className="ats-section-card"
      style={{
        marginTop: "1.1rem",
        padding: "1.15rem 1.25rem",
        borderRadius: "14px",
        border: "1px solid rgba(56, 189, 248, 0.22)",
        background:
          "linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(17, 24, 39, 0.78))",
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-start",
          gap: "1rem",
          flexWrap: "wrap",
          marginBottom: "0.9rem",
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.55rem", flexWrap: "wrap" }}>
            <Tags size={18} className="text-sky-400" />
            <h3 style={{ margin: 0, fontSize: "1.02rem", fontWeight: 700 }}>
              Saneamiento Inteligente & Taxonomía de Géneros (2 Niveles · LM Studio)
            </h3>
            <span
              style={{
                fontSize: "0.72rem",
                padding: "0.18rem 0.55rem",
                borderRadius: "999px",
                background: status?.llm_reachable
                  ? "rgba(16, 185, 129, 0.14)"
                  : "rgba(239, 68, 68, 0.14)",
                border: status?.llm_reachable
                  ? "1px solid rgba(16, 185, 129, 0.4)"
                  : "1px solid rgba(239, 68, 68, 0.4)",
                color: status?.llm_reachable ? "#6ee7b7" : "#fca5a5",
              }}
              title={status?.llm_base_url || undefined}
            >
              {status?.llm_reachable
                ? `LM Studio Online · ${formatLlmEndpointBadge(status?.llm_base_url)}`
                : `LM Studio Offline${status?.llm_base_url ? ` · ${formatLlmEndpointBadge(status.llm_base_url)}` : ""}`}
            </span>
          </div>
          <p
            style={{
              margin: "0.32rem 0 0",
              fontSize: "0.8rem",
              color: "var(--text-muted)",
              maxWidth: "72ch",
            }}
          >
            Normaliza por álbum/artista tus tags ruidosos en <strong>16 Macro-Géneros</strong> +{" "}
            <strong>Subgéneros Limpios</strong> en una capa separada de SQLite{" "}
            <em>(nunca modifica tus tags ID3/Vorbis ni el campo genre original)</em>.
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
          <button
            type="button"
            className="ats-btn-secondary"
            onClick={() => loadStatus(true)}
            title="Refrescar estado de LM Studio y métricas"
          >
            <RefreshCw size={13} />
            <span>Actualizar</span>
          </button>
        </div>
      </div>

      {/* KPIs rápidos */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(175px, 1fr))",
          gap: "0.65rem",
          marginBottom: "0.95rem",
        }}
      >
        <div
          style={{
            padding: "0.65rem 0.8rem",
            borderRadius: "10px",
            background: "rgba(15, 23, 42, 0.65)",
            border: "1px solid rgba(148, 163, 184, 0.16)",
          }}
        >
          <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
            Álbumes Clasificados
          </div>
          <div style={{ fontSize: "1.12rem", fontWeight: 700, marginTop: "0.15rem" }}>
            {classifiedAlbums.toLocaleString("es-ES")} / {totalAlbums.toLocaleString("es-ES")}{" "}
            <span style={{ fontSize: "0.78rem", color: "#38bdf8" }}>({coveragePct}%)</span>
          </div>
        </div>

        <div
          style={{
            padding: "0.65rem 0.8rem",
            borderRadius: "10px",
            background: "rgba(15, 23, 42, 0.65)",
            border: "1px solid rgba(148, 163, 184, 0.16)",
          }}
        >
          <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
            Pistas Cubiertas
          </div>
          <div style={{ fontSize: "1.12rem", fontWeight: 700, marginTop: "0.15rem" }}>
            {(summary?.classified_tracks ?? 0).toLocaleString("es-ES")}{" "}
            <span style={{ fontSize: "0.76rem", color: "var(--text-muted)", fontWeight: 500 }}>
              ({(summary?.pending_tracks ?? 0).toLocaleString("es-ES")} pend.)
            </span>
          </div>
        </div>

        <div
          style={{
            padding: "0.65rem 0.8rem",
            borderRadius: "10px",
            background: "rgba(15, 23, 42, 0.65)",
            border: "1px solid rgba(148, 163, 184, 0.16)",
          }}
        >
          <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
            Reducción de Ruido
          </div>
          <div style={{ fontSize: "1.05rem", fontWeight: 700, marginTop: "0.15rem" }}>
            {summary?.raw_distinct_genres ?? 0} crudos →{" "}
            <span style={{ color: "#10b981" }}>
              {summary?.clean_distinct_subgenres ?? 0} subgéneros
            </span>
          </div>
        </div>
      </div>

      {/* Controles */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "0.65rem",
          flexWrap: "wrap",
          marginBottom: "0.85rem",
        }}
      >
        <label style={{ display: "flex", alignItems: "center", gap: "0.4rem", fontSize: "0.78rem" }}>
          <Brain size={14} className="text-purple-400" />
          <span>Modelo:</span>
          <select
            className="discover-select"
            value={selectedModel}
            disabled={isBusy || !status?.available_models?.length}
            onChange={(e) => setSelectedModel(e.target.value)}
            style={{ maxWidth: "240px" }}
          >
            {(status?.available_models || []).length > 0 ? (
              status!.available_models.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))
            ) : (
              <option value="">{status?.model_used || "Sin modelo detectado"}</option>
            )}
          </select>
        </label>

        <label style={{ display: "flex", alignItems: "center", gap: "0.4rem", fontSize: "0.78rem" }}>
          <span>Batch paralelo:</span>
          <select
            className="discover-select"
            value={concurrency}
            disabled={isBusy}
            onChange={(e) => setConcurrency(Number(e.target.value))}
          >
            <option value={1}>1x (Secuencial)</option>
            <option value={2}>2x</option>
            <option value={3}>3x</option>
            <option value={4}>4x</option>
          </select>
        </label>

        {!isBusy ? (
          <>
            <button
              type="button"
              className="ats-btn-primary"
              disabled={loading || !status?.llm_reachable || pendingAlbums === 0}
              onClick={() => handleStart(false)}
            >
              <Play size={13} />
              <span>
                {pendingAlbums === 0 && totalAlbums > 0
                  ? "Todos los álbumes al día"
                  : `Clasificar pendientes (${pendingAlbums})`}
              </span>
            </button>

            <button
              type="button"
              className="ats-btn-secondary"
              disabled={loading || !status?.llm_reachable || totalAlbums === 0}
              onClick={() => handleStart(true)}
              title="Re-evaluar todos los álbumes con el modelo actual"
            >
              <RefreshCw size={13} />
              <span>Re-clasificar todo</span>
            </button>

            {(summary?.classified_albums ?? 0) > 0 && (
              <button
                type="button"
                className="ats-btn-danger"
                onClick={() => setConfirmClear((v) => !v)}
                title="Borrar únicamente la capa de taxonomía limpia (tracks.genre queda intacto)"
              >
                <Trash2 size={13} />
                <span>Limpiar capa</span>
              </button>
            )}
          </>
        ) : (
          <>
            {status?.is_paused ? (
              <button type="button" className="ats-btn-primary" onClick={handleResume}>
                <Play size={13} />
                <span>Reanudar</span>
              </button>
            ) : (
              <button type="button" className="ats-btn-secondary" onClick={handlePause}>
                <Pause size={13} />
                <span>Pausar</span>
              </button>
            )}
            <button type="button" className="ats-btn-danger" onClick={handleStop}>
              <Square size={13} />
              <span>Detener</span>
            </button>
          </>
        )}
      </div>

      {confirmClear && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "0.75rem",
            padding: "0.6rem 0.85rem",
            borderRadius: "10px",
            background: "rgba(239, 68, 68, 0.12)",
            border: "1px solid rgba(239, 68, 68, 0.35)",
            marginBottom: "0.8rem",
            fontSize: "0.78rem",
            flexWrap: "wrap",
          }}
        >
          <span style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <AlertTriangle size={14} className="text-red-400" />
            ¿Borrar la taxonomía generada? Los metadatos originales (`genre`) y archivos no se tocarán.
          </span>
          <div style={{ display: "flex", gap: "0.45rem" }}>
            <button
              type="button"
              className="ats-btn-secondary"
              onClick={() => setConfirmClear(false)}
            >
              Cancelar
            </button>
            <button type="button" className="ats-btn-danger" onClick={handleClear}>
              Confirmar borrado
            </button>
          </div>
        </div>
      )}

      {(isBusy || status?.state === "COMPLETED") && (status?.total_albums ?? 0) > 0 && (
        <div
          style={{
            padding: "0.65rem 0.85rem",
            borderRadius: "10px",
            background: "rgba(15, 23, 42, 0.72)",
            border: "1px solid rgba(56, 189, 248, 0.25)",
            marginBottom: "0.85rem",
            fontSize: "0.78rem",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              gap: "0.5rem",
              flexWrap: "wrap",
              marginBottom: "0.4rem",
            }}
          >
            <span>
              {status?.state === "COMPLETED" ? (
                <span style={{ color: "#34d399", display: "inline-flex", alignItems: "center", gap: "0.3rem" }}>
                  <Check size={13} /> Clasificación completada
                </span>
              ) : (
                <>
                  <strong>{status?.current_album || "Procesando..."}</strong>
                </>
              )}
            </span>
            <span style={{ color: "var(--text-muted)" }}>
              {status?.processed_albums}/{status?.total_albums} álbumes ({status?.progress_pct}%)
              {status?.eta_seconds != null && isBusy
                ? ` · ETA ~${formatHms(Math.ceil(status.eta_seconds))}`
                : ` · ${formatHms(status?.elapsed_seconds ?? 0)}`}
              {status?.failed_albums ? ` · ${status.failed_albums} errores` : ""}
            </span>
          </div>
          <div
            style={{
              height: "6px",
              borderRadius: "999px",
              background: "rgba(148, 163, 184, 0.18)",
              overflow: "hidden",
            }}
          >
            <div
              style={{
                width: `${Math.min(100, status?.progress_pct ?? 0)}%`,
                height: "100%",
                background: "linear-gradient(90deg, #38bdf8, #a855f7)",
                transition: "width 0.3s ease",
              }}
            />
          </div>
        </div>
      )}

      {(actionError || status?.last_error) && (
        <div
          style={{
            padding: "0.6rem 0.85rem",
            borderRadius: "10px",
            background: "rgba(239, 68, 68, 0.14)",
            border: "1px solid rgba(239, 68, 68, 0.4)",
            color: "#fecaca",
            fontSize: "0.78rem",
            marginBottom: "0.8rem",
          }}
        >
          {actionError || status?.last_error}
        </div>
      )}

      {/* Distribución por Macro-Género */}
      {summary && summary.classified_tracks > 0 && (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fill, minmax(210px, 1fr))",
            gap: "0.5rem",
          }}
        >
          {summary.distribution
            .filter((d) => d.track_count > 0)
            .map((d) => (
              <div
                key={d.id}
                style={{
                  padding: "0.55rem 0.7rem",
                  borderRadius: "10px",
                  background: "rgba(15, 23, 42, 0.55)",
                  border: `1px solid ${d.color_hex}44`,
                }}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    fontSize: "0.8rem",
                    fontWeight: 600,
                  }}
                >
                  <span style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}>
                    <span
                      style={{
                        width: "8px",
                        height: "8px",
                        borderRadius: "999px",
                        backgroundColor: d.color_hex,
                        boxShadow: `0 0 6px ${d.color_hex}`,
                      }}
                    />
                    {d.name}
                  </span>
                  <span style={{ fontSize: "0.73rem", color: "var(--text-muted)" }}>
                    {d.track_count.toLocaleString("es-ES")} pistas
                  </span>
                </div>
                {d.top_subgenres.length > 0 && (
                  <div
                    style={{
                      marginTop: "0.3rem",
                      fontSize: "0.7rem",
                      color: "var(--text-muted)",
                      whiteSpace: "nowrap",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                    title={d.top_subgenres.join(" · ")}
                  >
                    {d.top_subgenres.join(" · ")}
                  </div>
                )}
              </div>
            ))}
        </div>
      )}
    </section>
  );
};
