import React, { useEffect, useState } from "react";
import { Activity, AlertTriangle, Layers, Trash2 } from "lucide-react";
import { apiClient } from "../../api/client";
import { usePolling } from "../../hooks/usePolling";
import { GenreTaxonomySection } from "./GenreTaxonomySection";
import {
  ArtworkPrecacheStatusResponse,
  LyricsSettingsResponse,
  PipelineEstimateResponse,
  PipelineStatusResponse,
  PrecomputeStatusResponse,
  PresetType,
  ReanalysisPolicy,
  SettingsSectionId,
} from "../../types";
import { getUiPreferences, updateUiPreference } from "../../utils/uiPreferences";
import { ArtworkPrecacheSection } from "./ArtworkPrecacheSection";
import { LibraryHealthKpis } from "./LibraryHealthKpis";
import { PipelineConfigSection } from "./PipelineConfigSection";
import { PipelineExecutionMonitor } from "./PipelineExecutionMonitor";
import { PipelineFlowchart } from "./PipelineFlowchart";
import { PrecomputeModal } from "./PrecomputeModal";
import { PredictiveTimeCalculator } from "./PredictiveTimeCalculator";
import "./AnalysisTabSoulTheme.css";

const STORAGE_KEY_LAST_FOLDER = "sonic_anima_last_folder_path";
const STORAGE_KEY_PRESET = "sonic_anima_preferred_preset";
const STORAGE_KEY_ENRICH = "sonic_anima_include_enrichment";
const STORAGE_KEY_LASTFM_SYNC = "sonic_anima_include_lastfm_sync";
const STORAGE_KEY_PLEX_SYNC = "sonic_anima_include_plex_sync";
const STORAGE_KEY_PROJ = "sonic_anima_include_projections";
const STORAGE_KEY_SWEEP = "sonic_anima_full_constellation_sweep";
const STORAGE_KEY_LYRICS_RAG = "sonic_anima_include_lyrics_rag";
const STORAGE_KEY_LYRICS_LLM = "sonic_anima_include_lyrics_llm";
const SESSION_KEY_LAST_PIPELINE_STATUS = "sonic_anima_last_pipeline_status";

interface AnalysisTabProps {
  onNavigateToLyrics?: () => void;
  onNavigateToSettings?: (section?: SettingsSectionId) => void;
  isBackendConnected?: boolean;
  onRetryConnection?: () => void;
}

export const AnalysisTab: React.FC<AnalysisTabProps> = ({
  onNavigateToLyrics,
  onNavigateToSettings,
  isBackendConnected = true,
  onRetryConnection,
}) => {
  const [folderPath, setFolderPath] = useState<string>(() => {
    try {
      return localStorage.getItem(STORAGE_KEY_LAST_FOLDER) || "";
    } catch {
      return "";
    }
  });
  const [hasUserEditedPath, setHasUserEditedPath] = useState(false);

  const [selectedPreset, setSelectedPreset] = useState<PresetType>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY_PRESET);
      return saved === "FAST" || saved === "DEEP" ? saved : "DEEP";
    } catch {
      return "DEEP";
    }
  });

  const [includeEnrichment, setIncludeEnrichment] = useState<boolean>(() => {
    try {
      const val = localStorage.getItem(STORAGE_KEY_ENRICH);
      return val !== null ? val === "true" : true;
    } catch {
      return true;
    }
  });

  const [includeLastfmSync, setIncludeLastfmSync] = useState<boolean>(() => {
    try {
      const val = localStorage.getItem(STORAGE_KEY_LASTFM_SYNC);
      return val !== null ? val === "true" : true;
    } catch {
      return true;
    }
  });

  const [includePlexSync, setIncludePlexSync] = useState<boolean>(() => {
    try {
      const val = localStorage.getItem(STORAGE_KEY_PLEX_SYNC);
      return val !== null ? val === "true" : true;
    } catch {
      return true;
    }
  });

  const [includeProjections, setIncludeProjections] = useState<boolean>(() => {
    try {
      const val = localStorage.getItem(STORAGE_KEY_PROJ);
      return val !== null ? val === "true" : true;
    } catch {
      return true;
    }
  });

  const [fullConstellationSweep, setFullConstellationSweep] = useState<boolean>(() => {
    try {
      const val = localStorage.getItem(STORAGE_KEY_SWEEP);
      return val !== null ? val === "true" : true;
    } catch {
      return true;
    }
  });

  const [includeLyricsRag, setIncludeLyricsRag] = useState<boolean>(() => {
    try {
      const val = localStorage.getItem(STORAGE_KEY_LYRICS_RAG);
      return val !== null ? val === "true" : false;
    } catch {
      return false;
    }
  });

  const [includeLyricsLlm, setIncludeLyricsLlm] = useState<boolean>(() => {
    try {
      const val = localStorage.getItem(STORAGE_KEY_LYRICS_LLM);
      return val !== null ? val === "true" : true;
    } catch {
      return true;
    }
  });

  const [lyricsSettings, setLyricsSettings] = useState<LyricsSettingsResponse | null>(null);
  const [refreshingLyricsSettings, setRefreshingLyricsSettings] = useState(false);

  const [policy, setPolicy] = useState<ReanalysisPolicy>(() => getUiPreferences().preferredPolicy);
  const [recentFolders, setRecentFolders] = useState<string[]>([]);

  const [status, setStatus] = useState<PipelineStatusResponse | null>(() => {
    try {
      const cached = sessionStorage.getItem(SESSION_KEY_LAST_PIPELINE_STATUS);
      return cached ? (JSON.parse(cached) as PipelineStatusResponse) : null;
    } catch {
      return null;
    }
  });
  const [isStarting, setIsStarting] = useState(false);
  const [generalError, setGeneralError] = useState<string | null>(null);
  const [showMatrixModal, setShowMatrixModal] = useState(false);
  const [showClearConfirm, setShowClearConfirm] = useState(false);
  const [precomputeStatus, setPrecomputeStatus] = useState<PrecomputeStatusResponse | null>(null);
  const [artworkStatus, setArtworkStatus] = useState<ArtworkPrecacheStatusResponse | null>(null);
  const [estimate, setEstimate] = useState<PipelineEstimateResponse | null>(null);
  const [estimateLoading, setEstimateLoading] = useState<boolean>(false);
  const [estimateError, setEstimateError] = useState<string | null>(null);
  const [localDisconnected, setLocalDisconnected] = useState<boolean>(false);
  const [isServerBusy, setIsServerBusy] = useState<boolean>(false);
  const failuresRef = React.useRef<number>(0);
  const idleConfirmCountRef = React.useRef<number>(0);
  const userStoppedRef = React.useRef<boolean>(false);

  // Auto-esconder banner de error tras 7s para no desplazar ni bloquear la interfaz
  useEffect(() => {
    if (generalError) {
      const timer = setTimeout(() => {
        setGeneralError(null);
      }, 7000);
      return () => clearTimeout(timer);
    }
  }, [generalError]);

  const applyCommittedStatus = (nextStatus: PipelineStatusResponse) => {
    setStatus(nextStatus);
    try {
      sessionStorage.setItem(SESSION_KEY_LAST_PIPELINE_STATUS, JSON.stringify(nextStatus));
    } catch {
      // ignore
    }
  };

  const isDisconnected = !isBackendConnected || localDisconnected;

  const fetchPrecomputeStatus = async () => {
    try {
      const res = await apiClient.fetchPrecomputeStatus();
      setPrecomputeStatus(res);
    } catch {
      // ignore
    }
  };

  const handleOpenMatrixModal = () => {
    fetchPrecomputeStatus();
    setShowMatrixModal(true);
  };

  // Guardar preferencias
  const handleFolderPathChange = (newVal: string) => {
    setFolderPath(newVal);
    setHasUserEditedPath(true);
    updateUiPreference("lastFolderPath", newVal);
  };

  const handlePresetChange = (preset: PresetType) => {
    setSelectedPreset(preset);
    updateUiPreference("preferredPreset", preset);
  };

  const handlePolicyChange = (newPolicy: ReanalysisPolicy) => {
    setPolicy(newPolicy);
    updateUiPreference("preferredPolicy", newPolicy);
  };

  const handleIncludeEnrichmentChange = (val: boolean) => {
    setIncludeEnrichment(val);
    updateUiPreference("includeEnrichment", val);
  };

  const handleIncludeLastfmSyncChange = (val: boolean) => {
    setIncludeLastfmSync(val);
    updateUiPreference("includeLastfmSync", val);
  };

  const handleIncludePlexSyncChange = (val: boolean) => {
    setIncludePlexSync(val);
    updateUiPreference("includePlexSync", val);
  };

  const handleIncludeProjectionsChange = (val: boolean) => {
    setIncludeProjections(val);
    updateUiPreference("includeProjections", val);
  };

  const handleFullConstellationSweepChange = (val: boolean) => {
    setFullConstellationSweep(val);
    updateUiPreference("fullConstellationSweep", val);
  };

  const handleIncludeLyricsRagChange = (val: boolean) => {
    setIncludeLyricsRag(val);
    updateUiPreference("includeLyricsRag", val);
  };

  const handleIncludeLyricsLlmChange = (val: boolean) => {
    setIncludeLyricsLlm(val);
    updateUiPreference("includeLyricsLlm", val);
  };

  const refreshLyricsSettings = async (refresh: boolean = true) => {
    setRefreshingLyricsSettings(true);
    try {
      const res = await apiClient.getLyricsSettings(refresh);
      setLyricsSettings(res);
    } catch {
      // ignore
    } finally {
      setRefreshingLyricsSettings(false);
    }
  };

  // Cargar estado inicial y carpetas recientes con permanencia anti-parpadeo (histeresis)
  const fetchStatus = async () => {
    try {
      const st = await apiClient.fetchPipelineStatus(15000);
      failuresRef.current = 0;
      setLocalDisconnected(false);
      setIsServerBusy(false);

      setStatus((prev) => {
        const wasActive =
          prev?.state === "RUNNING" ||
          prev?.state === "PAUSED" ||
          prev?.state === "STOPPING";

        // Protección anti-parpadeo: si estaba en ejecución activa y llega un IDLE puntual
        // sin que el usuario haya pulsado Detener, exigimos al menos 3 confirmaciones consecutivas
        if (wasActive && st.state === "IDLE" && !userStoppedRef.current) {
          idleConfirmCountRef.current += 1;
          if (idleConfirmCountRef.current < 3) {
            return prev
              ? {
                  ...prev,
                  library_counts: st.library_counts || prev.library_counts,
                }
              : st;
          }
        } else {
          idleConfirmCountRef.current = 0;
          if (st.state === "RUNNING" || st.state === "PAUSED") {
            userStoppedRef.current = false;
          }
        }

        try {
          sessionStorage.setItem(SESSION_KEY_LAST_PIPELINE_STATUS, JSON.stringify(st));
        } catch {
          // ignore
        }
        return st;
      });

      // Si había un error previo de desconexión en generalError, restaurarlo
      setGeneralError((prev) => {
        if (prev && (prev.includes("servicio de fondo") || prev.includes("servidor backend"))) return null;
        return prev;
      });

      // Si el campo de carpeta está vacío, sincronizar con la última carpeta del backend
      setFolderPath((prev) => {
        if (!hasUserEditedPath && (!prev || prev.trim() === "")) {
          const suggested = st.folder_path || "";
          if (suggested) {
            try {
              localStorage.setItem(STORAGE_KEY_LAST_FOLDER, suggested);
            } catch {
              // ignore
            }
            return suggested;
          }
        }
        return prev;
      });
    } catch {
      failuresRef.current += 1;
      // Si falla pero son pocos intentos, esperar antes de declarar caída
      if (failuresRef.current < 4) {
        setIsServerBusy(true);
      } else {
        setLocalDisconnected(true);
        setIsServerBusy(false);
        setGeneralError(
          "⚠️ El servidor backend no responde en 127.0.0.1:8000. Comprueba el estado del servicio en la bandeja del sistema."
        );
      }
    }
  };

  const fetchArtworkStatus = async () => {
    try {
      const res = await apiClient.fetchArtworkPrecacheStatus();
      setArtworkStatus(res);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    fetchStatus();
    fetchArtworkStatus();
    refreshLyricsSettings(false);

    apiClient
      .fetchRecentFolders()
      .then((res) => {
        setRecentFolders(res.recent_folders || []);
        if (!folderPath && res.last_folder_path && !hasUserEditedPath) {
          setFolderPath(res.last_folder_path);
        }
      })
      .catch(() => {});
  }, []);

  const isArtworkActive =
    artworkStatus?.state === "RUNNING" ||
    artworkStatus?.state === "PAUSED" ||
    artworkStatus?.state === "STOPPING";

  const isPipelineRunning =
    status?.state === "RUNNING" || status?.state === "PAUSED";

  usePolling(fetchArtworkStatus, isArtworkActive ? 1000 : isPipelineRunning ? 2000 : 15000, true);

  // Polling dinámico adaptativo según la fase computacional
  const isBusy =
    status?.state === "RUNNING" ||
    status?.state === "PAUSED" ||
    status?.state === "STOPPING";

  const isMathIntensive =
    status?.current_phase_id === "constellations" ||
    status?.current_phase_id === "projections";

  // Si está en cálculos intensivos de constelaciones/proyecciones, usar 3s para no saturar el bucle
  const statusIntervalMs = isDisconnected ? 4000 : isMathIntensive ? 3000 : isBusy ? 1800 : 4000;
  usePolling(fetchStatus, statusIntervalMs, true);

  const totalTracksCount = status?.library_counts?.total_tracks;
  const completedTracksCount = status?.library_counts
    ? (status.library_counts.fast_count ?? 0) + (status.library_counts.deep_count ?? 0)
    : undefined;
  const isPipelineCompleted = status?.state === "COMPLETED";
  const [estimateTick, setEstimateTick] = useState<number>(0);

  usePolling(
    () => {
      if (!isBusy && !isDisconnected) {
        setEstimateTick((t) => t + 1);
      }
    },
    20000,
    !isBusy && !isDisconnected
  );

  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setEstimateLoading(true);
      setEstimateError(null);
      try {
        const res = await apiClient.fetchPipelineEstimate(
          {
            folder_path: folderPath,
            preset: selectedPreset,
            policy,
            include_enrichment: includeEnrichment,
            include_lastfm_sync: includeLastfmSync,
            include_plex_sync: includePlexSync,
            include_projections: includeProjections,
            full_constellation_sweep: fullConstellationSweep,
            include_lyrics_rag: includeLyricsRag,
            include_lyrics_llm: includeLyricsLlm,
          },
          controller.signal
        );
        setEstimate(res);
      } catch (err: any) {
        if (err?.name !== "AbortError") {
          setEstimateError(err?.message || "Error al estimar");
        }
      } finally {
        if (!controller.signal.aborted) {
          setEstimateLoading(false);
        }
      }
    }, 400);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [
    folderPath,
    selectedPreset,
    policy,
    includeEnrichment,
    includeLastfmSync,
    includePlexSync,
    includeProjections,
    fullConstellationSweep,
    includeLyricsRag,
    includeLyricsLlm,
    totalTracksCount,
    completedTracksCount,
    isPipelineCompleted,
    estimateTick,
  ]);

  const handleStartPipeline = async () => {
    setGeneralError(null);
    setIsStarting(true);
    userStoppedRef.current = false;
    idleConfirmCountRef.current = 0;
    try {
      try {
        localStorage.setItem(STORAGE_KEY_LAST_FOLDER, folderPath);
        apiClient.saveLastFolder(folderPath).catch(() => {});
      } catch {
        // ignore
      }

      const res = await apiClient.startPipeline({
        folder_path: folderPath,
        preset: selectedPreset,
        include_enrichment: includeEnrichment,
        include_lastfm_sync: includeLastfmSync,
        include_plex_sync: includePlexSync,
        include_projections_and_constellations: includeProjections,
        full_constellation_sweep: fullConstellationSweep,
        include_lyrics_rag: includeLyricsRag,
        include_lyrics_llm: includeLyricsLlm,
        policy,
        max_tracks: null,
      });
      applyCommittedStatus(res);
    } catch (err: any) {
      setGeneralError(err.message || "Error al iniciar el pipeline.");
    } finally {
      setIsStarting(false);
    }
  };

  const handleStartProjectionsOnly = async () => {
    setGeneralError(null);
    userStoppedRef.current = false;
    idleConfirmCountRef.current = 0;
    try {
      const res = await apiClient.startPipelineProjectionsOnly(false, fullConstellationSweep);
      applyCommittedStatus(res);
    } catch (err: any) {
      setGeneralError(err.message || "Error al generar proyecciones.");
    }
  };

  const handleStartConstellationsSweepOnly = async () => {
    setGeneralError(null);
    userStoppedRef.current = false;
    idleConfirmCountRef.current = 0;
    try {
      const res = await apiClient.startPipelineConstellationsSweep(false);
      applyCommittedStatus(res);
    } catch (err: any) {
      setGeneralError(err.message || "Error al ejecutar barrido de constelaciones.");
    }
  };

  const handlePause = async () => {
    try {
      const res = await apiClient.pausePipeline();
      applyCommittedStatus(res);
    } catch (err: any) {
      setGeneralError(err.message);
    }
  };

  const handleResume = async () => {
    userStoppedRef.current = false;
    idleConfirmCountRef.current = 0;
    try {
      const res = await apiClient.resumePipeline();
      applyCommittedStatus(res);
    } catch (err: any) {
      setGeneralError(err.message);
    }
  };

  const handleStop = async () => {
    userStoppedRef.current = true;
    idleConfirmCountRef.current = 3;
    try {
      const res = await apiClient.stopPipeline();
      applyCommittedStatus(res);
    } catch (err: any) {
      setGeneralError(err.message);
    }
  };

  const handleClearDatabase = async () => {
    try {
      await apiClient.clearDatabase();
      await Promise.all([fetchStatus(), fetchArtworkStatus()]);
    } catch (err: any) {
      setGeneralError(err.message || "Error al vaciar base de datos.");
    }
  };

  const isExecutionActive =
    status?.state === "RUNNING" ||
    status?.state === "PAUSED" ||
    status?.state === "STOPPING" ||
    status?.state === "COMPLETED";

  const shellStateClass = isDisconnected
    ? " is-disconnected"
    : status?.state === "RUNNING"
    ? " is-running"
    : status?.state === "PAUSED"
    ? " is-paused"
    : status?.state === "COMPLETED"
    ? " is-completed"
    : "";

  const statusPillText = isDisconnected
    ? "Servidor sin respuesta"
    : status?.state === "RUNNING"
    ? `Procesando (${Math.round(status?.overall_progress_pct ?? 0)}%)`
    : status?.state === "PAUSED"
    ? "Pipeline en pausa"
    : status?.state === "COMPLETED"
    ? "Galaxia 3D lista"
    : "Listo para procesar";

  return (
    <div className={`analysis-tab-shell ats-soul-theme${shellStateClass}`}>
      <div className="ats-inner-container">
        {/* Cabecera Hero Atmosférica */}
        <header className="ats-hero-header">
          <div className="ats-accent-bar" />
          <div className="ats-hero-title-wrap">
            <div className="ats-hero-icon" aria-hidden="true">
              <Activity size={20} />
            </div>
            <div className="ats-hero-title-text">
              <div className="ats-hero-heading-row">
                <h2 className="header-title">Centro de Procesamiento</h2>
                <span className="ats-status-pill">
                  {(status?.state === "RUNNING" || isArtworkActive) && !isDisconnected && (
                    <span className="ats-live-dot" />
                  )}
                  <span>{statusPillText}</span>
                </span>
              </div>
              <p className="header-subtitle">
                Audio → Metadatos → Mapa 3D → Letras
              </p>
            </div>
          </div>

          <div className="ats-hero-actions">
            <button
              type="button"
              className="ats-btn-secondary"
              onClick={handleOpenMatrixModal}
              title="Inspeccionar la caché en disco de UMAP 3D y Constelaciones HDBSCAN"
            >
              <Layers size={14} />
              <span>Caché Mapa 3D</span>
            </button>

            <button
              type="button"
              className="ats-btn-danger"
              onClick={() => setShowClearConfirm(true)}
              title="Borrar todos los datos de la biblioteca"
            >
              <Trash2 size={14} />
              <span>Vaciar BD</span>
            </button>
          </div>
        </header>

        {generalError && (
          <div className="analysis-error-banner">
            <span>{generalError}</span>
            <button type="button" onClick={() => setGeneralError(null)}>
              ×
            </button>
          </div>
        )}

        {/* 1. KPIs Rápidos de Diagnóstico */}
        <LibraryHealthKpis status={status} artworkStatus={artworkStatus} />

        {/* 2. Diagrama de Flujo Nodal Interactivo */}
        <PipelineFlowchart
          status={status}
          artworkStatus={artworkStatus}
          overallProgress={status?.overall_progress_pct ?? 0}
          isDisconnected={isDisconnected}
          isServerBusy={isServerBusy}
          includeLyricsRag={includeLyricsRag}
          includeLyricsLlm={includeLyricsLlm}
          lyricsSettings={lyricsSettings}
          onNavigateToLyrics={onNavigateToLyrics}
        />

        {/* 3. Monitor de Ejecución en Vivo (cuando está en marcha, pausado o completado) */}
        {isExecutionActive && status && (
          <PipelineExecutionMonitor
            status={status}
            onPause={handlePause}
            onResume={handleResume}
            onStop={handleStop}
            onGoToLyrics={onNavigateToLyrics}
            isDisconnected={isDisconnected}
            isServerBusy={isServerBusy}
            onRetryConnection={async () => {
              if (onRetryConnection) onRetryConnection();
              await fetchStatus();
            }}
          />
        )}

        {/* 4. Zona A (Orquestación 1-Clic + Calculadora + Lanzamiento) & Zona B (Integraciones Independientes) */}
        <PipelineConfigSection
          folderPath={folderPath}
          onFolderPathChange={handleFolderPathChange}
          recentFolders={recentFolders}
          selectedPreset={selectedPreset}
          onPresetChange={handlePresetChange}
          includeEnrichment={includeEnrichment}
          onIncludeEnrichmentChange={handleIncludeEnrichmentChange}
          includeLastfmSync={includeLastfmSync}
          onIncludeLastfmSyncChange={handleIncludeLastfmSyncChange}
          includePlexSync={includePlexSync}
          onIncludePlexSyncChange={handleIncludePlexSyncChange}
          includeProjections={includeProjections}
          onIncludeProjectionsChange={handleIncludeProjectionsChange}
          fullConstellationSweep={fullConstellationSweep}
          onFullConstellationSweepChange={handleFullConstellationSweepChange}
          includeLyricsRag={includeLyricsRag}
          onIncludeLyricsRagChange={handleIncludeLyricsRagChange}
          includeLyricsLlm={includeLyricsLlm}
          onIncludeLyricsLlmChange={handleIncludeLyricsLlmChange}
          lyricsSettings={lyricsSettings}
          refreshingLyricsSettings={refreshingLyricsSettings}
          onRefreshLyricsSettings={() => refreshLyricsSettings(true)}
          onNavigateToLyrics={onNavigateToLyrics}
          onNavigateToSettings={onNavigateToSettings}
          policy={policy}
          onPolicyChange={handlePolicyChange}
          hasLastfmKey={Boolean(status?.has_lastfm_key)}
          lastfmUsername={status?.lastfm_username || ""}
          onLastfmKeySaved={fetchStatus}
          onStartPipeline={handleStartPipeline}
          onStartProjectionsOnly={handleStartProjectionsOnly}
          onStartConstellationsSweepOnly={handleStartConstellationsSweepOnly}
          isArtworkActive={isArtworkActive}
          presetAudioEstimates={estimate?.audio_by_preset}
          predictiveSlot={
            <PredictiveTimeCalculator
              estimate={estimate}
              loading={estimateLoading}
              error={estimateError}
            />
          }
          artworkSlot={
            <ArtworkPrecacheSection
              artworkStatus={artworkStatus}
              pipelineStatus={status}
              onStatusChange={setArtworkStatus}
            />
          }
          isStarting={isStarting}
        />

        <GenreTaxonomySection />

        {/* Modal de inspección de matriz 3D y pre-cálculo masivo */}
        <PrecomputeModal
          isOpen={showMatrixModal}
          onClose={() => setShowMatrixModal(false)}
          cacheStatus={precomputeStatus}
          onRefreshStatus={fetchPrecomputeStatus}
          onStatusUpdate={setPrecomputeStatus}
        />

        {/* Modal de confirmación para vaciar base de datos */}
        {showClearConfirm && (
          <div className="pipeline-modal-backdrop">
            <div className="pipeline-modal-card danger-card">
              <div className="modal-top text-red">
                <AlertTriangle size={20} />
                <h3>¿Eliminar toda la base de datos de música?</h3>
              </div>
              <p className="modal-desc">
                Esta acción eliminará todas las canciones analizadas, descriptores DSP, embeddings
                neuronales y caché de proyecciones. No se puede deshacer.
              </p>
              <div className="modal-actions-row">
                <button
                  type="button"
                  className="btn-modal-cancel"
                  onClick={() => setShowClearConfirm(false)}
                >
                  Cancelar
                </button>
                <button
                  type="button"
                  className="btn-modal-danger"
                  onClick={() => {
                    setShowClearConfirm(false);
                    void handleClearDatabase();
                  }}
                >
                  Sí, Eliminar Todo
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
export default AnalysisTab;
