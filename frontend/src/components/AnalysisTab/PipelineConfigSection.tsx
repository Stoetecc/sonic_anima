import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  Brain,
  Check,
  FolderSearch,
  Globe,
  History,
  Key,
  Layers,
  Link2,
  Pause,
  Play,
  RefreshCw,
  RotateCw,
  Server,
  Sparkles,
  Square,
  Star,
  Trash2,
  User,
  Zap,
} from "lucide-react";
import { apiClient } from "../../api/client";
import { usePolling } from "../../hooks/usePolling";
import { formatLlmEndpointBadge } from "../../utils/llmEndpoints";
import { updateUiPreference } from "../../utils/uiPreferences";
import { formatDuration } from "./PredictiveTimeCalculator";
import {
  LastFmSettingsResponse,
  LastFmSyncMode,
  LastFmSyncStatusResponse,
  LyricsSettingsResponse,
  PipelinePresetAudioEstimate,
  PlexSettingsResponse,
  PlexSourceMode,
  PlexSyncStatusResponse,
  PlexTestResponse,
  PresetType,
  ReanalysisPolicy,
  SettingsSectionId,
} from "../../types";

interface PresetFeature {
  title: string;
  desc: string;
}

interface PresetCardConfig {
  id: PresetType;
  name: string;
  recommended?: boolean;
  tagline: string;
  chips: string[];
  gains: string[];
  tech: {
    config: string;
    hardware: string;
    details: PresetFeature[];
  };
}

const PRESET_CARDS: PresetCardConfig[] = [
  {
    id: "FAST",
    name: "Rápido",
    tagline: "Primera pasada en minutos. Solo CPU, sin IA.",
    chips: ["CPU", "Fragmento de 45 s", "Sin IA"],
    gains: [
      "Volumen y dinámica (LUFS)",
      "Ritmo y textura básicos",
      "Metadatos del archivo",
    ],
    tech: {
      config: "16 kHz Mono · Ventana Central 45s · Modo Mapa: Solo DSP",
      hardware: "Dominio Temporal + I/O (CPU Multiproceso)",
      details: [
        {
          title: "Metadatos y biblioteca",
          desc: "Título, artista, álbum, año, duración y calidad técnica del archivo.",
        },
        {
          title: "Sonoridad y volumen",
          desc: "Nivel de volumen percibido (LUFS), potencia media y presencia de señal.",
        },
        {
          title: "Rango dinámico",
          desc: "Contraste entre los pasajes suaves y los picos de mayor intensidad.",
        },
        {
          title: "Percusividad básica",
          desc: "Identificación rápida de ritmo y textura acústica general.",
        },
      ],
    },
  },
  {
    id: "DEEP",
    name: "Completo",
    recommended: true,
    tagline: "Pista entera con IA en GPU. Necesario para similitud acústica y Constelaciones.",
    chips: ["CPU + GPU", "Pista completa", "MERT · CLAP · Beat This!"],
    gains: [
      "BPM y compás precisos",
      "Similitud de estilo y timbre (IA)",
      "Separación voz/percusión y control Hi-Res",
    ],
    tech: {
      config: "44.1 kHz Full-Track + GPU CUDA FP16",
      hardware: "Pista 100% Íntegra + HPSS GPU Exacto + MERT + CLAP + Beat This! Ritmo IA (CUDA)",
      details: [
        {
          title: "Ritmo y compás neuronal (Beat This!)",
          desc: "Transformer en GPU: BPM exacto sin saltos de octava (Vaporwave/Barber Beats) y cambios de métrica (Tool/Prog).",
        },
        {
          title: "Separación melódica y rítmica",
          desc: "Aísla voces e instrumentos armónicos frente a percusión en GPU.",
        },
        {
          title: "Auditoría de calidad Hi-Res",
          desc: "Comprueba frecuencias ultrasónicas para verificar fidelidad auténtica.",
        },
        {
          title: "IA musical fundacional (MERT + CLAP)",
          desc: "Comprensión profunda de armonía, timbres, estilo, atmósfera y evolución del tema.",
        },
      ],
    },
  },
];

interface PipelineConfigSectionProps {
  folderPath: string;
  onFolderPathChange: (path: string) => void;
  recentFolders: string[];
  selectedPreset: PresetType;
  onPresetChange: (preset: PresetType) => void;
  includeEnrichment: boolean;
  onIncludeEnrichmentChange: (enabled: boolean) => void;
  includeLastfmSync: boolean;
  onIncludeLastfmSyncChange: (enabled: boolean) => void;
  includePlexSync?: boolean;
  onIncludePlexSyncChange?: (enabled: boolean) => void;
  includeProjections: boolean;
  onIncludeProjectionsChange: (enabled: boolean) => void;
  fullConstellationSweep: boolean;
  onFullConstellationSweepChange: (enabled: boolean) => void;
  includeLyricsRag?: boolean;
  onIncludeLyricsRagChange?: (enabled: boolean) => void;
  includeLyricsLlm?: boolean;
  onIncludeLyricsLlmChange?: (enabled: boolean) => void;
  lyricsSettings?: LyricsSettingsResponse | null;
  refreshingLyricsSettings?: boolean;
  onRefreshLyricsSettings?: () => void;
  onNavigateToLyrics?: () => void;
  onNavigateToSettings?: (section?: SettingsSectionId) => void;
  policy: ReanalysisPolicy;
  onPolicyChange: (policy: ReanalysisPolicy) => void;
  hasLastfmKey: boolean;
  lastfmUsername?: string;
  onLastfmKeySaved: () => void;
  onStartPipeline: () => void;
  onStartProjectionsOnly: () => void;
  onStartConstellationsSweepOnly: () => void;
  onOpenMatrixModal?: () => void;
  onClearDatabase?: () => void;
  predictiveSlot?: React.ReactNode;
  artworkSlot?: React.ReactNode;
  isArtworkActive?: boolean;
  presetAudioEstimates?: Record<string, PipelinePresetAudioEstimate>;
  isStarting: boolean;
}

export const PipelineConfigSection: React.FC<PipelineConfigSectionProps> = ({
  folderPath,
  onFolderPathChange,
  recentFolders,
  selectedPreset,
  onPresetChange,
  includeEnrichment,
  onIncludeEnrichmentChange,
  includeLastfmSync,
  onIncludeLastfmSyncChange,
  includePlexSync = true,
  onIncludePlexSyncChange,
  includeProjections,
  onIncludeProjectionsChange,
  fullConstellationSweep,
  onFullConstellationSweepChange,
  includeLyricsRag = false,
  onIncludeLyricsRagChange,
  includeLyricsLlm = true,
  onIncludeLyricsLlmChange,
  lyricsSettings = null,
  refreshingLyricsSettings = false,
  onRefreshLyricsSettings,
  onNavigateToLyrics,
  onNavigateToSettings,
  policy,
  onPolicyChange,
  hasLastfmKey,
  lastfmUsername = "",
  onLastfmKeySaved,
  onStartPipeline,
  onStartProjectionsOnly,
  onStartConstellationsSweepOnly,
  onOpenMatrixModal,
  onClearDatabase,
  predictiveSlot,
  artworkSlot,
  isArtworkActive = false,
  presetAudioEstimates,
  isStarting,
}) => {
  const [integrationFilter, setIntegrationFilter] = useState<
    "all" | "lastfm" | "plex" | "artwork"
  >("all");
  const [showLastfmModal, setShowLastfmModal] = useState(false);
  const [lastfmKeyInput, setLastfmKeyInput] = useState("");
  const [lastfmUserInput, setLastfmUserInput] = useState("");
  const [savingKey, setSavingKey] = useState(false);
  const [showClearConfirm, setShowClearConfirm] = useState(false);

  const [lastfmSettings, setLastfmSettings] = useState<LastFmSettingsResponse | null>(null);
  const [syncStatus, setSyncStatus] = useState<LastFmSyncStatusResponse | null>(null);
  const [syncBusy, setSyncBusy] = useState(false);
  const [syncMsg, setSyncMsg] = useState<string | null>(null);
  const [syncErr, setSyncErr] = useState<string | null>(null);
  const [lastfmHistoryScope, setLastfmHistoryScope] = useState<"RECENT" | "FULL">(() => {
    try {
      const saved = localStorage.getItem("mgs_lastfm_history_scope");
      return saved === "FULL" ? "FULL" : "RECENT";
    } catch {
      return "RECENT";
    }
  });
  const [lastfmWindowMonths, setLastfmWindowMonths] = useState<number>(() => {
    try {
      const raw = Number(localStorage.getItem("mgs_lastfm_history_months"));
      if (Number.isFinite(raw) && raw >= 1 && raw <= 60) return Math.round(raw);
    } catch {
      // ignore
    }
    return 4;
  });
  const [lastfmMonthsDraft, setLastfmMonthsDraft] = useState<string>(() => {
    try {
      const raw = Number(localStorage.getItem("mgs_lastfm_history_months"));
      if (Number.isFinite(raw) && raw >= 1 && raw <= 60) return String(Math.round(raw));
    } catch {
      // ignore
    }
    return "4";
  });

  const [showPlexModal, setShowPlexModal] = useState(false);
  const [plexSettings, setPlexSettings] = useState<PlexSettingsResponse | null>(null);
  const [plexStatus, setPlexStatus] = useState<PlexSyncStatusResponse | null>(null);
  const [plexModeInput, setPlexModeInput] = useState<PlexSourceMode>("api");
  const [plexUrlInput, setPlexUrlInput] = useState("http://127.0.0.1:32400");
  const [plexTokenInput, setPlexTokenInput] = useState("");
  const [plexDbInput, setPlexDbInput] = useState("");
  const [plexSaving, setPlexSaving] = useState(false);
  const [plexTesting, setPlexTesting] = useState(false);
  const [plexTestResult, setPlexTestResult] = useState<PlexTestResponse | null>(null);
  const [plexTestErr, setPlexTestErr] = useState<string | null>(null);
  const [plexBusy, setPlexBusy] = useState(false);
  const [plexMsg, setPlexMsg] = useState<string | null>(null);
  const [plexErr, setPlexErr] = useState<string | null>(null);

  const refreshLastfmInfo = async () => {
    try {
      const [settingsRes, syncRes] = await Promise.all([
        apiClient.fetchLastFmSetting(),
        apiClient.fetchLastFmSyncStatus(),
      ]);
      setLastfmSettings(settingsRes);
      setSyncStatus(syncRes);
    } catch {
      // ignore
    }
  };

  const refreshPlexInfo = async () => {
    try {
      const [settingsRes, statusRes] = await Promise.all([
        apiClient.fetchPlexSettings(),
        apiClient.fetchPlexSyncStatus(),
      ]);
      setPlexSettings(settingsRes);
      setPlexStatus(statusRes);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    refreshLastfmInfo();
    refreshPlexInfo();
  }, []);

  const isSyncRunning = syncStatus?.state === "RUNNING";
  const isSyncPaused = syncStatus?.state === "PAUSED";
  const isSyncActive = isSyncRunning || isSyncPaused;
  const isPlexActive = plexStatus?.state === "RUNNING";

  usePolling(
    async () => {
      try {
        const res = await apiClient.fetchLastFmSyncStatus();
        setSyncStatus(res);
      } catch {
        // ignore
      }
    },
    isSyncActive ? 1200 : 12000,
    true
  );

  usePolling(
    async () => {
      try {
        const res = await apiClient.fetchPlexSyncStatus();
        setPlexStatus(res);
      } catch {
        // ignore
      }
    },
    isPlexActive ? 1000 : 15000,
    true
  );

  const effectiveHasKey = lastfmSettings?.has_key ?? hasLastfmKey;
  const effectiveUsername = lastfmSettings?.username || syncStatus?.username || lastfmUsername || "";
  const trazaEnabled = Boolean(lastfmSettings?.traza_enabled || syncStatus?.traza_enabled);
  const canSyncScrobbles = trazaEnabled || (effectiveHasKey && Boolean(effectiveUsername));
  const lfmSummary = syncStatus?.summary || lastfmSettings?.summary;

  const effectivePlexMode: PlexSourceMode =
    (plexStatus?.source_mode || plexSettings?.source_mode) === "sqlite" ? "sqlite" : "api";
  const effectivePlexConfigured = plexStatus?.is_configured ?? plexSettings?.is_configured ?? false;
  const effectivePlexUrl = plexStatus?.server_url || plexSettings?.server_url || "";
  const effectivePlexHasToken = plexStatus?.has_token ?? plexSettings?.has_token ?? false;
  const effectivePlexDbPath = plexStatus?.db_path || plexSettings?.db_path || "";
  const plexSummary = plexStatus?.summary || plexSettings?.summary;

  const openLastfmModal = () => {
    setLastfmUserInput(effectiveUsername);
    setLastfmKeyInput("");
    setShowLastfmModal(true);
  };

  const handleSaveKey = async () => {
    const payload: { api_key?: string; username?: string } = {};
    if (lastfmKeyInput.trim()) payload.api_key = lastfmKeyInput.trim();
    if (lastfmUserInput.trim() || lastfmUserInput === "") payload.username = lastfmUserInput.trim();
    if (!payload.api_key && payload.username === undefined) return;
    try {
      setSavingKey(true);
      setSyncErr(null);
      const updated = await apiClient.updateLastFmSetting(payload);
      setLastfmSettings(updated);
      onLastfmKeySaved();
      await refreshLastfmInfo();
      setShowLastfmModal(false);
      setLastfmKeyInput("");
    } catch (err: any) {
      setSyncErr(err?.message || "No se pudo guardar la configuración de Last.fm.");
    } finally {
      setSavingKey(false);
    }
  };

  const handleSelectHistoryScope = (scope: "RECENT" | "FULL") => {
    setLastfmHistoryScope(scope);
    updateUiPreference("lastfmHistoryScope", scope);
  };

  const commitWindowMonths = (rawValue: string): number => {
    const parsed = Number.parseInt(rawValue, 10);
    const clamped = Number.isFinite(parsed) ? Math.max(1, Math.min(60, parsed)) : 4;
    setLastfmWindowMonths(clamped);
    setLastfmMonthsDraft(String(clamped));
    updateUiPreference("lastfmHistoryMonths", clamped);
    return clamped;
  };

  const handleMonthsInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const nextVal = e.target.value;
    setLastfmMonthsDraft(nextVal);
    if (lastfmHistoryScope !== "RECENT") {
      handleSelectHistoryScope("RECENT");
    }
    const parsed = Number.parseInt(nextVal, 10);
    if (Number.isFinite(parsed) && parsed >= 1 && parsed <= 60) {
      setLastfmWindowMonths(parsed);
      updateUiPreference("lastfmHistoryMonths", parsed);
    }
  };

  const handleStartLastfmSync = async (mode: LastFmSyncMode, months?: number) => {
    try {
      setSyncBusy(true);
      setSyncErr(null);
      setSyncMsg(null);
      const effectiveMonths =
        mode === "RECENT" ? (months ?? commitWindowMonths(lastfmMonthsDraft)) : undefined;
      const res = await apiClient.startLastFmSync(mode, true, effectiveMonths);
      setSyncStatus(res);
    } catch (err: any) {
      setSyncErr(err?.message || "No se pudo iniciar la sincronización de Last.fm.");
    } finally {
      setSyncBusy(false);
    }
  };

  const handlePauseLastfmSync = async () => {
    try {
      const res = await apiClient.pauseLastFmSync();
      setSyncStatus(res);
    } catch (err: any) {
      setSyncErr(err?.message || "Error al pausar sincronización.");
    }
  };

  const handleResumeLastfmSync = async () => {
    try {
      const res = await apiClient.resumeLastFmSync();
      setSyncStatus(res);
    } catch (err: any) {
      setSyncErr(err?.message || "Error al reanudar sincronización.");
    }
  };

  const handleStopLastfmSync = async () => {
    try {
      const res = await apiClient.stopLastFmSync();
      setSyncStatus(res);
    } catch (err: any) {
      setSyncErr(err?.message || "Error al detener sincronización.");
    }
  };

  const handleRelinkLocalTracks = async () => {
    try {
      setSyncBusy(true);
      setSyncErr(null);
      setSyncMsg(null);
      const res = await apiClient.relinkLastFmLocalTracks();
      setSyncStatus(res);
      const relinked = res.summary?.relinked_scrobbles ?? 0;
      setSyncMsg(
        `Re-vinculación completada: ${relinked} scrobbles asociados a tu biblioteca local.`
      );
    } catch (err: any) {
      setSyncErr(err?.message || "Error al re-vincular pistas locales.");
    } finally {
      setSyncBusy(false);
    }
  };

  const openPlexModal = () => {
    setPlexModeInput(effectivePlexMode);
    setPlexUrlInput(effectivePlexUrl);
    setPlexTokenInput("");
    setPlexDbInput(effectivePlexDbPath);
    setPlexTestResult(null);
    setPlexTestErr(null);
    setShowPlexModal(true);
  };

  const handleTestPlexConnection = async () => {
    try {
      setPlexTesting(true);
      setPlexTestResult(null);
      setPlexTestErr(null);
      const res = await apiClient.testPlexConnection(
        plexModeInput === "sqlite"
          ? { source_mode: "sqlite", db_path: plexDbInput.trim() }
          : {
              source_mode: "api",
              server_url: plexUrlInput.trim(),
              token: plexTokenInput.trim() || undefined,
            }
      );
      setPlexTestResult(res);
    } catch (err: any) {
      setPlexTestErr(err?.message || "No se pudo conectar con Plex.");
    } finally {
      setPlexTesting(false);
    }
  };

  const handleSavePlexSettings = async () => {
    try {
      setPlexSaving(true);
      setPlexErr(null);
      const payload: {
        source_mode: PlexSourceMode;
        server_url?: string;
        token?: string;
        db_path?: string;
      } = {
        source_mode: plexModeInput,
        server_url: plexUrlInput.trim(),
        db_path: plexDbInput.trim(),
      };
      if (plexTokenInput.trim()) {
        payload.token = plexTokenInput.trim();
      }
      const updated = await apiClient.updatePlexSettings(payload);
      setPlexSettings(updated);
      await refreshPlexInfo();
      onLastfmKeySaved();
      setShowPlexModal(false);
      setPlexTokenInput("");
      setPlexMsg("Configuración de Plex guardada correctamente.");
    } catch (err: any) {
      setPlexTestErr(err?.message || "Error al guardar configuración de Plex.");
    } finally {
      setPlexSaving(false);
    }
  };

  const handleStartPlexSync = async () => {
    try {
      setPlexBusy(true);
      setPlexErr(null);
      setPlexMsg(null);
      const res = await apiClient.startPlexSync(effectivePlexMode);
      setPlexStatus(res);
    } catch (err: any) {
      setPlexErr(err?.message || "No se pudo iniciar la sincronización de Plex.");
    } finally {
      setPlexBusy(false);
    }
  };

  const handleStopPlexSync = async () => {
    try {
      const res = await apiClient.stopPlexSync();
      setPlexStatus(res);
    } catch (err: any) {
      setPlexErr(err?.message || "Error al detener la sincronización de Plex.");
    }
  };

  const handleRelinkPlexTracks = async () => {
    try {
      setPlexBusy(true);
      setPlexErr(null);
      setPlexMsg(null);
      const res = await apiClient.relinkPlexLocalTracks();
      setPlexStatus(res);
      setPlexMsg(
        `Re-vinculación Plex completada: ${res.summary?.matched_plex_items ?? 0} pistas vinculadas (${res.summary?.stars_5_count ?? 0} de 5★).`
      );
    } catch (err: any) {
      setPlexErr(err?.message || "Error al re-vincular estrellas de Plex.");
    } finally {
      setPlexBusy(false);
    }
  };

  const formatLastfmDate = (iso?: string | null) => {
    if (!iso) return "—";
    try {
      return new Date(iso).toLocaleString("es-ES", {
        day: "2-digit",
        month: "short",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return iso;
    }
  };

  const formatSyncEta = (sec?: number | null) => {
    if (sec === undefined || sec === null || sec <= 0) return null;
    if (sec < 60) return `~${Math.round(sec)}s`;
    const m = Math.floor(sec / 60);
    const s = Math.round(sec % 60);
    return `~${m}m ${s}s`;
  };

  return (
    <div className="pipeline-config-wrapper">
      {/* ZONA A: Panel Maestro del Pipeline Unificado (1-Clic) */}
      <section className="ats-master-panel">
        <div className="ats-panel-head">
          <div className="ats-panel-title-wrap">
            <span className="ats-panel-icon" aria-hidden="true">
              <Zap size={17} />
            </span>
            <div>
              <h3>Pipeline de procesamiento</h3>
              <p className="ats-panel-sub">
                Elige carpeta, perfil y fases, y lánzalo
              </p>
            </div>
          </div>
          <span className="ats-config-summary-pill">
            Perfil {selectedPreset} · {policy === "UPGRADE_QUALITY" ? "Mejorar calidad" : "Solo nuevas"}
          </span>
        </div>

        {/* Paso 1: Origen de la Biblioteca */}
        <div className="ats-step-block">
          <div className="ats-step-head">
            <span className="ats-step-num">1</span>
            <span className="ats-step-title">Origen de la Biblioteca</span>
            <span className="ats-step-hint">
              Carpeta raíz y qué reanalizar
            </span>
          </div>

          <div className="ats-subcard ats-source-bar">
            <div className="ats-source-input-group">
              <span className="ats-source-icon" aria-hidden="true">
                <FolderSearch size={16} />
              </span>
              <input
                type="text"
                className="folder-input-text"
                aria-label="Ruta de la Carpeta de Música"
                placeholder="Ej: E:\Musica\Coleccion (FLAC, WAV, MP3)"
                value={folderPath}
                onChange={(e) => onFolderPathChange(e.target.value)}
              />
              {recentFolders.length > 0 && (
                <select
                  className="recent-folders-select"
                  aria-label="Carpetas recientes"
                  value=""
                  onChange={(e) => {
                    if (e.target.value) onFolderPathChange(e.target.value);
                  }}
                >
                  <option value="">Recientes...</option>
                  {recentFolders.map((f) => (
                    <option key={f} value={f}>
                      {f}
                    </option>
                  ))}
                </select>
              )}
            </div>

            <span className="ats-source-divider" aria-hidden="true" />

            <label
              className={`toggle-switch-label ats-policy-toggle-pill ${
                policy === "UPGRADE_QUALITY" ? "is-upgrade" : "is-new-only"
              }`}
              title={
                policy === "UPGRADE_QUALITY"
                  ? "Procesa pistas nuevas y mejora calidad de pistas FAST pendientes a DEEP"
                  : "Omite pistas ya analizadas y procesa únicamente pistas nuevas"
              }
            >
              <input
                type="checkbox"
                checked={policy === "UPGRADE_QUALITY"}
                onChange={(e) =>
                  onPolicyChange(e.target.checked ? "UPGRADE_QUALITY" : "UNANALYZED_ONLY")
                }
              />
              <span className="toggle-slider ats-toggle-compact" />
              <span className="ats-policy-toggle-text">
                {policy === "UPGRADE_QUALITY" ? "Mejorar calidad" : "Solo nuevas"}
              </span>
            </label>
          </div>
        </div>

        {/* Paso 2: Perfil de análisis */}
        <div className="ats-step-block">
          <div className="ats-step-head">
            <span className="ats-step-num">2</span>
            <span className="ats-step-title">Perfil de análisis</span>
          </div>

          <div className="preset-cards-grid">
            {PRESET_CARDS.map((card) => {
              const isSelected = selectedPreset === card.id;
              const audioEst = presetAudioEstimates?.[card.id];
              return (
                <div
                  key={card.id}
                  className={`preset-selection-card ${isSelected ? "selected" : ""}`}
                  onClick={() => onPresetChange(card.id)}
                >
                  <div className="preset-card-top">
                    <div className="preset-header-info">
                      <span className="preset-card-title">{card.name}</span>
                      {card.recommended && (
                        <span className="preset-rec-badge">Recomendado</span>
                      )}
                    </div>
                    <div className={`preset-radio-indicator ${isSelected ? "active" : ""}`}>
                      {isSelected && <Check size={14} />}
                    </div>
                  </div>

                  <p className="preset-card-tagline">{card.tagline}</p>

                  <div className="preset-chips-row">
                    {card.chips.map((chip) => (
                      <span key={chip} className="preset-chip">
                        {chip}
                      </span>
                    ))}
                  </div>

                  <ul className="preset-gains-list">
                    {card.gains.map((gain) => (
                      <li key={gain}>
                        <Check size={13} />
                        <span>{gain}</span>
                      </li>
                    ))}
                  </ul>

                  {audioEst && (
                    <div className="preset-lib-est">
                      {audioEst.items === 0
                        ? "Tu biblioteca: al día"
                        : `Tu biblioteca: ${formatDuration(audioEst.seconds)} · ${audioEst.items.toLocaleString("es-ES")} pistas`}
                    </div>
                  )}

                  <details
                    className="preset-tech-details"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <summary>Detalles técnicos</summary>
                    <div className="preset-tech-body">
                      <div className="preset-sample-spec">
                        <span className="spec-label">Configuración:</span>
                        <span className="spec-val">{card.tech.config}</span>
                      </div>
                      <div className="preset-hardware-pill">
                        <span className="hw-icon">⚡</span>
                        <span className="hw-text">{card.tech.hardware}</span>
                      </div>
                      <div className="preset-features-list">
                        {card.tech.details.map((feat, idx) => (
                          <div key={idx} className="feat-item">
                            <span className="feat-bullet">▪</span>
                            <div className="feat-content">
                              <strong>{feat.title}:</strong> {feat.desc}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </details>
                </div>
              );
            })}
          </div>
        </div>

        {/* Paso 3: Fases incluidas */}
        <div className="ats-step-block">
          <div className="ats-step-head">
            <span className="ats-step-num">3</span>
            <span className="ats-step-title">Fases incluidas</span>
            <span className="ats-step-hint">
              El escaneo y el análisis de audio van siempre
            </span>
          </div>

          <div className="ats-phases-grid">
            {/* Fase A: Enriquecimiento Online */}
            <div
              className={`toggle-card ${includeEnrichment ? "is-enabled" : ""}`}
              title="Recoge géneros auténticos y etiquetas comunitarias con caché persistente por álbum."
            >
              <label className="toggle-switch-label">
                <input
                  type="checkbox"
                  checked={includeEnrichment}
                  onChange={(e) => onIncludeEnrichmentChange(e.target.checked)}
                />
                <span className="toggle-slider" />
                <div className="toggle-text-wrap">
                  <span className="toggle-title">
                    <Globe size={16} className="text-purple" />
                    Géneros y etiquetas online
                  </span>
                  <span className="toggle-desc">
                    MusicBrainz + Last.fm, con caché por álbum.
                  </span>
                </div>
              </label>

              <div className="lastfm-status-row">
                <span className={`lastfm-badge ${effectiveHasKey ? "connected" : "missing"}`}>
                  <Key size={12} />
                  {effectiveHasKey ? "API Key Last.fm Configurada" : "Sin API Key de Last.fm"}
                </span>
                <button type="button" className="btn-link-key" onClick={openLastfmModal}>
                  {effectiveHasKey ? "Configurar Cuenta / Clave" : "+ Configurar Last.fm"}
                </button>
              </div>
            </div>

            {/* Fase B: Mapa 3D y Constelaciones */}
            <div
              className={`toggle-card ${includeProjections ? "is-enabled" : ""}`}
              title="Genera la proyección UMAP 3D Ultra-Híbrida (DSP + MERT + CLAP), cascos convexos P85 y puentes MST listos en disco (0 ms)."
            >
              <label className="toggle-switch-label">
                <input
                  type="checkbox"
                  checked={includeProjections}
                  onChange={(e) => onIncludeProjectionsChange(e.target.checked)}
                />
                <span className="toggle-slider" />
                <div className="toggle-text-wrap">
                  <span className="toggle-title">
                    <Sparkles size={16} className="text-cyan" />
                    Mapa 3D y Constelaciones
                  </span>
                  <span className="toggle-desc">
                    Deja el mapa listo para abrirlo al instante.
                  </span>
                </div>
              </label>

              {includeProjections && (
                <div
                  className="sub-toggle-card sweep-subtoggle"
                  title="Precomputa las 46 variantes de granularidad 3D (10..120 pistas + absorción de polvo) para deslizar la escala de constelaciones en 0 ms."
                >
                  <label className="toggle-switch-label sweep-subtoggle-label">
                    <input
                      type="checkbox"
                      checked={fullConstellationSweep}
                      onChange={(e) => onFullConstellationSweepChange(e.target.checked)}
                    />
                    <span className="toggle-slider" />
                    <div className="toggle-text-wrap">
                      <span className="toggle-title sub-title">
                        <Zap size={14} className="text-amber" />
                        Todas las escalas de constelación
                      </span>
                      <span className="toggle-desc">
                        El deslizador de escala responde al instante; tarda algo más.
                      </span>
                    </div>
                  </label>
                </div>
              )}
            </div>

            {/* Fase C: Sincronización Incremental Last.fm */}
            <div
              className={`toggle-card ${includeLastfmSync ? "is-enabled" : ""}`}
              title="Actualiza tus últimas reproducciones y re-vincula scrobbles contra las pistas nuevas al finalizar el análisis."
            >
              <label className="toggle-switch-label">
                <input
                  type="checkbox"
                  checked={includeLastfmSync}
                  onChange={(e) => onIncludeLastfmSyncChange(e.target.checked)}
                />
                <span className="toggle-slider" />
                <div className="toggle-text-wrap">
                  <span className="toggle-title">
                    <History size={16} className="text-pink" />
                    Scrobbles de Last.fm
                  </span>
                  <span className="toggle-desc">
                    Trae tus últimas escuchas y las vincula a tus pistas.
                  </span>
                </div>
              </label>

              <div className="lastfm-status-row">
                <span
                  className={`lastfm-badge ${
                    trazaEnabled || effectiveUsername ? "connected" : "missing"
                  }`}
                >
                  <User size={12} />
                  {trazaEnabled
                    ? "Fuente: Traza"
                    : effectiveUsername
                      ? `@${effectiveUsername}`
                      : "Usuario sin configurar"}
                </span>
                <button type="button" className="btn-link-key" onClick={openLastfmModal}>
                  Configurar Cuenta
                </button>
              </div>
            </div>

            {/* Fase D: Importación de Estrellas Plex */}
            <div
              className={`toggle-card ${includePlexSync ? "is-enabled" : ""}`}
              title="Cruza valoraciones de Plex por ruta física y metadatos para integrarlas en filtros 3D y rankings líricos."
            >
              <label className="toggle-switch-label">
                <input
                  type="checkbox"
                  checked={includePlexSync}
                  onChange={(e) => onIncludePlexSyncChange?.(e.target.checked)}
                />
                <span className="toggle-slider" />
                <div className="toggle-text-wrap">
                  <span className="toggle-title">
                    <Star size={16} className="text-amber" />
                    Estrellas de Plex
                  </span>
                  <span className="toggle-desc">
                    Importa tus valoraciones 1–5★.
                  </span>
                </div>
              </label>

              <div className="lastfm-status-row">
                <span className={`lastfm-badge ${effectivePlexConfigured ? "connected" : "missing"}`}>
                  <Server size={12} />
                  {effectivePlexConfigured
                    ? effectivePlexMode === "sqlite"
                      ? "SQLite Read-Only OK"
                      : "Plex API Configurado"
                    : "Plex sin configurar"}
                </span>
                <button type="button" className="btn-link-key" onClick={openPlexModal}>
                  Configurar Plex
                </button>
              </div>
            </div>

            {/* Fase E: Base de Datos Temática de Letras, LM Studio / Ollama & Chatbot RAG */}
            <div
              className={`toggle-card toggle-card-wide ${includeLyricsRag ? "is-enabled" : ""}`}
              title="Captura letras locales (.lrc / metadata) y LRCLIB, indexa FTS5 BM25 y ejecuta el análisis temático IA al terminar el Mapa 3D (con la VRAM acústica ya libre)."
            >
              <label className="toggle-switch-label">
                <input
                  type="checkbox"
                  checked={includeLyricsRag}
                  onChange={(e) => onIncludeLyricsRagChange?.(e.target.checked)}
                />
                <span className="toggle-slider" />
                <div className="toggle-text-wrap">
                  <span className="toggle-title">
                    <BookOpen size={16} className="text-purple" />
                    Letras y análisis temático
                  </span>
                  <span className="toggle-desc">
                    Busca letras (.lrc, tags, LRCLIB) y las indexa para el chatbot.
                  </span>
                </div>
              </label>

              {includeLyricsRag && (
                <div
                  className="sub-toggle-card sweep-subtoggle"
                  title="Extrae macro-temas, sub-temas y perfiles conceptuales de álbum. Si LM Studio / Ollama está apagado, esta subfase se omite sin error tras capturar las letras."
                >
                  <label className="toggle-switch-label sweep-subtoggle-label">
                    <input
                      type="checkbox"
                      checked={includeLyricsLlm}
                      onChange={(e) => onIncludeLyricsLlmChange?.(e.target.checked)}
                    />
                    <span className="toggle-slider" />
                    <div className="toggle-text-wrap">
                      <span className="toggle-title sub-title">
                        <Brain size={14} className="text-purple" />
                        Análisis temático con IA
                      </span>
                      <span className="toggle-desc">
                        Temas por canción y por álbum con LM Studio; si no está disponible, se omite.
                      </span>
                    </div>
                  </label>
                </div>
              )}

              <div className="lastfm-status-row">
                <span
                  className={`lastfm-badge ${
                    lyricsSettings?.ollama_reachable ? "connected" : "missing"
                  }`}
                  title={lyricsSettings?.ollama_base_url || undefined}
                >
                  <Server size={12} />
                  {lyricsSettings?.ollama_reachable
                    ? `LLM Conectado · ${formatLlmEndpointBadge(lyricsSettings.ollama_base_url)} (${lyricsSettings.ollama_model || "modelo activo"})`
                    : `LLM sin conexión (${formatLlmEndpointBadge(lyricsSettings?.ollama_base_url)})`}
                </span>
                <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                  {onRefreshLyricsSettings && (
                    <button
                      type="button"
                      className="btn-link-key"
                      onClick={onRefreshLyricsSettings}
                      disabled={refreshingLyricsSettings}
                      title="Volver a comprobar conexión con LM Studio / Ollama"
                    >
                      <RefreshCw
                        size={11}
                        className={refreshingLyricsSettings ? "spin" : ""}
                        style={{ marginRight: "0.25rem", verticalAlign: "-1px" }}
                      />
                      Comprobar LLM
                    </button>
                  )}
                  {onNavigateToLyrics && (
                    <button type="button" className="btn-link-key" onClick={onNavigateToLyrics}>
                      Abrir Letras & RAG
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Paso 4: Tiempo estimado y lanzamiento */}
        <div className="ats-step-block">
          <div className="ats-step-head">
            <span className="ats-step-num">4</span>
            <span className="ats-step-title">Tiempo estimado y lanzamiento</span>
          </div>

          <div className="ats-launch-dock">
            {predictiveSlot}

            <div className="pipeline-action-bar">
              <button
                type="button"
                className="btn-start-master-pipeline"
                disabled={isStarting || !folderPath.trim()}
                onClick={onStartPipeline}
              >
                <Play size={20} fill="currentColor" />
                <span>Iniciar procesamiento</span>
              </button>

              <button
                type="button"
                className="btn-projections-only"
                onClick={onStartProjectionsOnly}
                title="Regenera únicamente la proyección UMAP 3D Ultra-Híbrida y sus constelaciones HDBSCAN sin re-analizar audio"
              >
                <RotateCw size={16} />
                <span>Solo Mapa 3D & Constelaciones</span>
              </button>

              <button
                type="button"
                className="btn-constellations-sweep-only"
                onClick={onStartConstellationsSweepOnly}
                title="Precomputa las 46 variantes de escala HDBSCAN 3D (10..120 pistas + absorción de polvo) sobre el mapa UMAP 3D"
              >
                <Zap size={16} />
                <span>Solo escalas de constelación</span>
              </button>

              {onOpenMatrixModal && (
                <button
                  type="button"
                  className="btn-open-matrix-modal"
                  onClick={onOpenMatrixModal}
                  title="Inspeccionar el estado de caché de UMAP 3D y Constelaciones HDBSCAN"
                >
                  <Layers size={16} />
                  <span>Caché Mapa 3D</span>
                </button>
              )}

              {onClearDatabase && (
                <button
                  type="button"
                  className="btn-clear-db-trigger"
                  onClick={() => setShowClearConfirm(true)}
                  title="Borrar todos los datos de la biblioteca"
                >
                  <Trash2 size={16} />
                  <span>Vaciar BD</span>
                </button>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* ZONA B: Integraciones y Mantenimiento Independiente */}
      <section className="ats-integrations-panel">
        <div className="ats-integrations-head">
          <div className="ats-panel-title-wrap">
            <span className="ats-panel-icon purple" aria-hidden="true">
              <Layers size={17} />
            </span>
            <div>
              <h3>Integraciones y Mantenimiento Independiente</h3>
              <p className="ats-panel-sub">
                Sincroniza Last.fm, importa estrellas de Plex o genera previews WebP de forma independiente
              </p>
            </div>
          </div>

          <div className="ats-seg-tabs" role="tablist" aria-label="Filtrar utilidades independientes">
            <button
              type="button"
              role="tab"
              aria-selected={integrationFilter === "all"}
              className={`ats-seg-tab ${integrationFilter === "all" ? "active" : ""}`}
              onClick={() => setIntegrationFilter("all")}
            >
              Todas ({artworkSlot ? 3 : 2})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={integrationFilter === "lastfm"}
              className={`ats-seg-tab ${integrationFilter === "lastfm" ? "active" : ""}`}
              onClick={() => setIntegrationFilter("lastfm")}
            >
              {isSyncActive && <span className="ats-live-dot" />}
              Last.fm
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={integrationFilter === "plex"}
              className={`ats-seg-tab ${integrationFilter === "plex" ? "active" : ""}`}
              onClick={() => setIntegrationFilter("plex")}
            >
              {isPlexActive && <span className="ats-live-dot" />}
              Plex
            </button>
            {artworkSlot && (
              <button
                type="button"
                role="tab"
                aria-selected={integrationFilter === "artwork"}
                className={`ats-seg-tab ${integrationFilter === "artwork" ? "active" : ""}`}
                onClick={() => setIntegrationFilter("artwork")}
              >
                {isArtworkActive && <span className="ats-live-dot" />}
                Carátulas WebP
              </button>
            )}
          </div>
        </div>

        {integrationFilter !== "artwork" && (
          <div
            className={`ats-integrations-grid${
              integrationFilter !== "all" ? " is-single" : ""
            }`}
          >
            {/* Last.fm Scrobbles */}
            {(integrationFilter === "all" || integrationFilter === "lastfm") && (
              <div className="config-block lastfm-sync-block">
                <div className="lastfm-sync-header">
                  <div className="config-block-header">
                    <History size={18} className="text-pink" />
                    <h4 className="config-block-title">
                      Historial de Escuchas (Scrobbles) de Last.fm
                    </h4>
                  </div>
                  <div className="lastfm-account-pills">
                    {trazaEnabled && (
                      <span className="lastfm-badge connected" title="Sincronización canónica desde Traza sin consultar Last.fm directamente">
                        Vía Traza
                      </span>
                    )}
                    <span
                      className={`lastfm-badge ${effectiveUsername ? "connected" : "missing"}`}
                    >
                      <User size={12} />
                      {effectiveUsername ? `@${effectiveUsername}` : "Usuario sin configurar"}
                    </span>
                    <span className={`lastfm-badge ${effectiveHasKey ? "connected" : "missing"}`}>
                      <Key size={12} />
                      {effectiveHasKey ? "API Key OK" : "Sin API Key"}
                    </span>
                    <button
                      type="button"
                      className="btn-link-key"
                      onClick={() =>
                        onNavigateToSettings
                          ? onNavigateToSettings("integrations")
                          : openLastfmModal()
                      }
                      title={
                        onNavigateToSettings
                          ? "Configurar cuenta y API Key de Last.fm en Opciones"
                          : undefined
                      }
                    >
                      {onNavigateToSettings ? "Configurar en Opciones" : "Configurar Cuenta / Clave"}
                    </button>
                  </div>
                </div>

                <p className="lastfm-sync-desc">
                  Descarga tu historial cronológico de reproducciones desde Last.fm, empárejalos de
                  forma tolerante con tus archivos locales (conservando también scrobbles externos
                  para futuras re-vinculaciones) y proyéctalos en la Galaxia 3D.
                </p>

                <div className="lastfm-kpi-grid">
                  <div className="lastfm-kpi-pill">
                    <span className="kpi-lbl">Scrobbles Totales</span>
                    <strong className="kpi-num">
                      {(lfmSummary?.total_scrobbles ?? 0).toLocaleString("es-ES")}
                    </strong>
                  </div>
                  <div className="lastfm-kpi-pill">
                    <span className="kpi-lbl">Vinculados en Biblioteca</span>
                    <strong className="kpi-num text-cyan">
                      {(lfmSummary?.matched_scrobbles ?? 0).toLocaleString("es-ES")}
                      {lfmSummary && lfmSummary.total_scrobbles > 0 && (
                        <small className="kpi-sub">
                          {" "}
                          ({Math.round((lfmSummary.matched_scrobbles / lfmSummary.total_scrobbles) * 100)}
                          % · {lfmSummary.tracks_with_plays.toLocaleString("es-ES")} pistas)
                        </small>
                      )}
                    </strong>
                  </div>
                  <div className="lastfm-kpi-pill">
                    <span className="kpi-lbl">Última Escucha</span>
                    <strong className="kpi-num kpi-date">
                      {formatLastfmDate(lfmSummary?.last_scrobble_at)}
                    </strong>
                  </div>
                </div>

                <div className="lastfm-sync-controls-row">
                  <span className="artwork-pending-hint">
                    {includeLastfmSync
                      ? "✓ Incluido automáticamente en el Pipeline 1-Clic"
                      : "Ejecución manual (omitido en el Pipeline 1-Clic)"}
                  </span>

                  <div className="lastfm-sync-buttons">
                    {!isSyncActive ? (
                      <>
                        <button
                          type="button"
                          className="btn-lastfm-sync primary"
                          disabled={syncBusy || !canSyncScrobbles}
                          onClick={() => handleStartLastfmSync("INCREMENTAL")}
                          title="Descarga solo los scrobbles nuevos desde Traza / Last.fm"
                        >
                          <RefreshCw size={14} />
                          <span>Sincronizar Nuevas (Incremental)</span>
                        </button>
                        <div className="lastfm-history-control">
                          <div
                            className="lastfm-scope-toggle"
                            role="group"
                            aria-label="Alcance de descarga manual de historial"
                          >
                            <button
                              type="button"
                              className={`lastfm-scope-opt ${
                                lastfmHistoryScope === "RECENT" ? "active" : ""
                              }`}
                              onClick={() => handleSelectHistoryScope("RECENT")}
                              title="Descargar y reconciliar solo los últimos X meses sin tocar scrobbles más antiguos"
                            >
                              <span>Últimos</span>
                              <input
                                type="number"
                                min={1}
                                max={60}
                                value={lastfmMonthsDraft}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  if (lastfmHistoryScope !== "RECENT") {
                                    handleSelectHistoryScope("RECENT");
                                  }
                                }}
                                onChange={handleMonthsInputChange}
                                onBlur={() => commitWindowMonths(lastfmMonthsDraft)}
                                className="lastfm-months-input"
                                aria-label="Número de meses recientes a sincronizar"
                              />
                              <span>{lastfmWindowMonths === 1 ? "mes" : "meses"}</span>
                            </button>
                            <button
                              type="button"
                              className={`lastfm-scope-opt ${
                                lastfmHistoryScope === "FULL" ? "active" : ""
                              }`}
                              onClick={() => handleSelectHistoryScope("FULL")}
                              title="Cambiar el botón manual para descargar todo el historial completo"
                            >
                              Todo
                            </button>
                          </div>

                          <button
                            type="button"
                            className="btn-lastfm-sync secondary"
                            disabled={syncBusy || !canSyncScrobbles}
                            onClick={() =>
                              lastfmHistoryScope === "RECENT"
                                ? handleStartLastfmSync("RECENT", commitWindowMonths(lastfmMonthsDraft))
                                : handleStartLastfmSync("FULL")
                            }
                            title={
                              lastfmHistoryScope === "RECENT"
                                ? `Descarga y reconcilia solo los últimos ${lastfmWindowMonths} ${
                                    lastfmWindowMonths === 1 ? "mes" : "meses"
                                  } sin modificar scrobbles anteriores`
                                : "Recorre y reconcilia todo tu historial histórico completo en Last.fm"
                            }
                          >
                            <History size={14} />
                            <span>
                              {lastfmHistoryScope === "RECENT"
                                ? `Últimos ${lastfmWindowMonths} ${
                                    lastfmWindowMonths === 1 ? "mes" : "meses"
                                  }`
                                : "Historial Completo"}
                            </span>
                          </button>
                        </div>
                        <button
                          type="button"
                          className="btn-lastfm-sync subtle"
                          disabled={syncBusy}
                          onClick={handleRelinkLocalTracks}
                          title="Re-vincula scrobbles guardados sin coincidencia contra las pistas locales actuales"
                        >
                          <Link2 size={14} />
                          <span>Re-vincular Locales</span>
                        </button>
                      </>
                    ) : (
                      <>
                        {isSyncRunning ? (
                          <button
                            type="button"
                            className="btn-lastfm-sync secondary"
                            onClick={handlePauseLastfmSync}
                          >
                            <Pause size={14} />
                            <span>Pausar</span>
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="btn-lastfm-sync primary"
                            onClick={handleResumeLastfmSync}
                          >
                            <Play size={14} fill="currentColor" />
                            <span>Reanudar</span>
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn-lastfm-sync danger"
                          onClick={handleStopLastfmSync}
                        >
                          <Square size={14} />
                          <span>Detener</span>
                        </button>
                      </>
                    )}
                  </div>
                </div>

                {(isSyncActive || (syncStatus && syncStatus.scrobbles_fetched > 0)) && (
                  <div className="lastfm-live-progress">
                    <div className="live-progress-meta">
                      <span>
                        Estado: <strong>{syncStatus?.state}</strong> ·{" "}
                        {syncStatus?.mode === "RECENT"
                          ? `Últimos ${syncStatus?.window_months ?? lastfmWindowMonths} ${
                              (syncStatus?.window_months ?? lastfmWindowMonths) === 1
                                ? "mes"
                                : "meses"
                            }`
                          : syncStatus?.mode === "FULL"
                          ? "Historial completo"
                          : "Incremental"}{" "}
                        · Fase:{" "}
                        <em>
                          {syncStatus?.phase === "recent_tracks"
                            ? "Descargando Scrobbles"
                            : syncStatus?.phase === "relinking"
                            ? "Re-vinculando biblioteca local"
                            : "Completado"}
                        </em>
                        {syncStatus && syncStatus.total_pages > 0 && (
                          <>
                            {" "}
                            · Página {syncStatus.current_page} / {syncStatus.total_pages}
                          </>
                        )}
                      </span>
                      <span>
                        Scrobbles:{" "}
                        <strong>{syncStatus?.scrobbles_fetched.toLocaleString("es-ES")}</strong> (
                        {syncStatus?.scrobbles_inserted.toLocaleString("es-ES")} nuevos ·{" "}
                        {syncStatus?.scrobbles_matched.toLocaleString("es-ES")} match
                        {(syncStatus?.scrobbles_removed ?? 0) > 0 && (
                          <>
                            {" "}
                            · {syncStatus!.scrobbles_removed!.toLocaleString("es-ES")}{" "}
                            edit./borrados
                          </>
                        )}
                        )
                        {syncStatus && syncStatus.items_per_sec > 0 && (
                          <> · {syncStatus.items_per_sec} ítems/s</>
                        )}
                        {formatSyncEta(syncStatus?.eta_seconds) && (
                          <> · ETA {formatSyncEta(syncStatus?.eta_seconds)}</>
                        )}
                      </span>
                    </div>
                    <div className="progress-bar-track">
                      <div
                        className="progress-bar-fill"
                        style={{
                          width: `${
                            syncStatus?.state === "COMPLETED"
                              ? 100
                              : syncStatus && syncStatus.total_pages > 0
                              ? Math.min(
                                  100,
                                  Math.round(
                                    (syncStatus.current_page / syncStatus.total_pages) * 100
                                  )
                                )
                              : 0
                          }%`,
                        }}
                      />
                    </div>
                  </div>
                )}

                {syncMsg && <div className="lastfm-feedback-ok">{syncMsg}</div>}
                {(syncErr || syncStatus?.last_error) && (
                  <div className="lastfm-feedback-err">{syncErr || syncStatus?.last_error}</div>
                )}
              </div>
            )}

            {/* Plex Media Server */}
            {(integrationFilter === "all" || integrationFilter === "plex") && (
              <div className="config-block plex-sync-block">
                <div className="lastfm-sync-header">
                  <div className="config-block-header">
                    <Star size={18} className="text-amber" />
                    <h4 className="config-block-title">
                      Valoraciones por Estrellas de Plex Media Server
                    </h4>
                  </div>
                  <div className="lastfm-account-pills">
                    <span className="lastfm-badge connected">
                      <Server size={12} />
                      {effectivePlexMode === "sqlite" ? "SQLite Read-Only" : "API HTTP Local"}
                    </span>
                    <span
                      className={`lastfm-badge ${
                        effectivePlexConfigured ? "connected" : "missing"
                      }`}
                    >
                      <Key size={12} />
                      {effectivePlexConfigured
                        ? effectivePlexMode === "sqlite"
                          ? "BD Configurada"
                          : effectivePlexUrl
                        : "Sin configurar"}
                    </span>
                    <button
                      type="button"
                      className="btn-link-key"
                      onClick={() =>
                        onNavigateToSettings
                          ? onNavigateToSettings("integrations")
                          : openPlexModal()
                      }
                      title={
                        onNavigateToSettings
                          ? "Configurar conexión de Plex Media Server en Opciones"
                          : undefined
                      }
                    >
                      {onNavigateToSettings ? "Configurar en Opciones" : "Configurar Plex"}
                    </button>
                  </div>
                </div>

                <p className="lastfm-sync-desc">
                  Importa tus puntuaciones de <strong>1 a 5 estrellas</strong> desde Plex (vía API
                  HTTP local con <code>X-Plex-Token</code> o leyendo{" "}
                  <code>com.plexapp.plugins.library.db</code>). Cruce por ruta física (con
                  traducción SMB/UNC) y fallback por metadatos.
                </p>

                <div className="lastfm-kpi-grid">
                  <div className="lastfm-kpi-pill">
                    <span className="kpi-lbl">⭐ Pistas 5★</span>
                    <strong className="kpi-num text-amber">
                      {(plexSummary?.stars_5_count ?? 0).toLocaleString("es-ES")}
                    </strong>
                  </div>
                  <div className="lastfm-kpi-pill">
                    <span className="kpi-lbl">🌟 Pistas 4★+</span>
                    <strong className="kpi-num text-amber">
                      {(plexSummary?.stars_4plus_count ?? 0).toLocaleString("es-ES")}
                    </strong>
                  </div>
                  <div className="lastfm-kpi-pill">
                    <span className="kpi-lbl">Valoradas en Biblioteca</span>
                    <strong className="kpi-num text-cyan">
                      {(plexSummary?.rated_tracks_local ?? 0).toLocaleString("es-ES")}
                      {plexSummary && plexSummary.total_plex_items > 0 && (
                        <small className="kpi-sub">
                          {" "}
                          ({plexSummary.matched_plex_items.toLocaleString("es-ES")}/
                          {plexSummary.total_plex_items.toLocaleString("es-ES")} match ·{" "}
                          {plexSummary.avg_rating.toFixed(1)}★)
                        </small>
                      )}
                    </strong>
                  </div>
                  <div className="lastfm-kpi-pill">
                    <span className="kpi-lbl">Última Sincronización</span>
                    <strong className="kpi-num kpi-date">
                      {formatLastfmDate(plexSummary?.last_sync_at)}
                    </strong>
                  </div>
                </div>

                <div className="lastfm-sync-controls-row">
                  <span className="artwork-pending-hint">
                    {includePlexSync
                      ? "✓ Incluido automáticamente en el Pipeline 1-Clic"
                      : "Ejecución manual (omitido en el Pipeline 1-Clic)"}
                  </span>

                  <div className="lastfm-sync-buttons">
                    {!isPlexActive ? (
                      <>
                        <button
                          type="button"
                          className="btn-lastfm-sync amber"
                          disabled={plexBusy || !effectivePlexConfigured}
                          onClick={handleStartPlexSync}
                          title="Importa todas las valoraciones (1-5★) desde Plex Media Server"
                        >
                          <Star size={14} />
                          <span>Sincronizar Estrellas Plex</span>
                        </button>
                        <button
                          type="button"
                          className="btn-lastfm-sync subtle"
                          disabled={plexBusy}
                          onClick={handleRelinkPlexTracks}
                          title="Re-vincula las estrellas de Plex ya importadas contra las rutas actuales de tu biblioteca"
                        >
                          <Link2 size={14} />
                          <span>Re-vincular Locales</span>
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        className="btn-lastfm-sync danger"
                        onClick={handleStopPlexSync}
                      >
                        <Square size={14} />
                        <span>Detener</span>
                      </button>
                    )}
                  </div>
                </div>

                {(isPlexActive ||
                  (plexStatus &&
                    plexStatus.state === "COMPLETED" &&
                    plexStatus.tracks_scanned > 0)) && (
                  <div className="lastfm-live-progress">
                    <div className="live-progress-meta">
                      <span>
                        Estado: <strong>{plexStatus?.state}</strong> · Fase:{" "}
                        <em>
                          {plexStatus?.phase === "fetching"
                            ? "Leyendo biblioteca Plex"
                            : plexStatus?.phase === "matching"
                            ? "Cruzando rutas y metadatos"
                            : plexStatus?.phase === "saving"
                            ? "Guardando estrellas en SQLite"
                            : "Completado"}
                        </em>
                      </span>
                      <span>
                        Escaneadas:{" "}
                        <strong>{plexStatus?.tracks_scanned.toLocaleString("es-ES")}</strong> · Con
                        estrellas:{" "}
                        <strong>{plexStatus?.rated_tracks_found.toLocaleString("es-ES")}</strong> ·
                        Match:{" "}
                        <strong>{plexStatus?.tracks_matched.toLocaleString("es-ES")}</strong> (
                        {plexStatus?.matched_by_path.toLocaleString("es-ES")} ruta /{" "}
                        {plexStatus?.matched_by_metadata.toLocaleString("es-ES")} metadatos)
                      </span>
                    </div>
                  </div>
                )}

                {plexMsg && <div className="lastfm-feedback-ok">{plexMsg}</div>}
                {(plexErr || plexStatus?.last_error) && (
                  <div className="lastfm-feedback-err">{plexErr || plexStatus?.last_error}</div>
                )}
              </div>
            )}
          </div>
        )}

        {(integrationFilter === "all" || integrationFilter === "artwork") && artworkSlot}
      </section>

      {/* Modal para configurar Cuenta y API Key de Last.fm */}
      {showLastfmModal && (
        <div className="pipeline-modal-backdrop">
          <div className="pipeline-modal-card">
            <div className="modal-top">
              <Key size={18} className="text-purple" />
              <h3>Configurar Cuenta y API Key de Last.fm</h3>
            </div>
            <p className="modal-desc">
              Introduce tu nombre de usuario público de Last.fm (para sincronizar scrobbles) y tu API Key gratuita de
              Last.fm. Se guardan localmente en SQLite.
            </p>
            <div className="modal-field-group">
              <label className="modal-field-label">Nombre de Usuario de Last.fm</label>
              <input
                type="text"
                className="modal-key-input"
                placeholder="Ej: tu_usuario_lastfm"
                value={lastfmUserInput}
                onChange={(e) => setLastfmUserInput(e.target.value)}
              />
            </div>
            <div className="modal-field-group">
              <label className="modal-field-label">
                API Key de Last.fm {effectiveHasKey ? "(opcional si deseas mantener la actual)" : ""}
              </label>
              <input
                type="text"
                className="modal-key-input"
                placeholder={
                  effectiveHasKey
                    ? "Dejar vacío para conservar la clave guardada..."
                    : "Pega aquí tu Last.fm API Key..."
                }
                value={lastfmKeyInput}
                onChange={(e) => setLastfmKeyInput(e.target.value)}
              />
            </div>
            <div className="modal-actions-row">
              <button
                type="button"
                className="btn-modal-cancel"
                onClick={() => setShowLastfmModal(false)}
              >
                Cancelar
              </button>
              <button
                type="button"
                className="btn-modal-save"
                disabled={savingKey || (!lastfmKeyInput.trim() && !lastfmUserInput.trim())}
                onClick={handleSaveKey}
              >
                {savingKey ? "Guardando..." : "Guardar en SQLite"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Modal para configurar Plex Media Server (API HTTP o SQLite Read-Only) */}
      {showPlexModal && (
        <div className="pipeline-modal-backdrop">
          <div className="pipeline-modal-card">
            <div className="modal-top">
              <Star size={18} className="text-amber" />
              <h3>Configurar Plex Media Server (Estrellas 1–5★)</h3>
            </div>
            <p className="modal-desc">
              Elige cómo leer tus puntuaciones de Plex: conectando directamente a la API HTTP de tu servidor (recomendado
              para Plex en red local) o abriendo en modo solo-lectura el archivo{" "}
              <code>com.plexapp.plugins.library.db</code>.
            </p>

            <div className="plex-mode-tabs">
              <button
                type="button"
                className={`plex-mode-tab ${plexModeInput === "api" ? "active" : ""}`}
                onClick={() => {
                  setPlexModeInput("api");
                  setPlexTestResult(null);
                  setPlexTestErr(null);
                }}
              >
                API HTTP Local (Recomendado)
              </button>
              <button
                type="button"
                className={`plex-mode-tab ${plexModeInput === "sqlite" ? "active" : ""}`}
                onClick={() => {
                  setPlexModeInput("sqlite");
                  setPlexTestResult(null);
                  setPlexTestErr(null);
                }}
              >
                SQLite Read-Only (.db)
              </button>
            </div>

            {plexModeInput === "api" ? (
              <>
                <div className="modal-field-group">
                  <label className="modal-field-label">URL del Servidor Plex</label>
                  <input
                    type="text"
                    className="modal-key-input"
                    placeholder="http://127.0.0.1:32400"
                    value={plexUrlInput}
                    onChange={(e) => setPlexUrlInput(e.target.value)}
                  />
                </div>
                <div className="modal-field-group">
                  <label className="modal-field-label">
                    X-Plex-Token {effectivePlexHasToken ? "(opcional si deseas mantener el guardado)" : ""}
                  </label>
                  <input
                    type="password"
                    className="modal-key-input"
                    placeholder={
                      effectivePlexHasToken
                        ? "Dejar vacío para conservar el token guardado..."
                        : "Pega aquí tu X-Plex-Token..."
                    }
                    value={plexTokenInput}
                    onChange={(e) => setPlexTokenInput(e.target.value)}
                  />
                </div>
              </>
            ) : (
              <div className="modal-field-group">
                <label className="modal-field-label">Ruta a com.plexapp.plugins.library.db</label>
                <input
                  type="text"
                  className="modal-key-input"
                  placeholder="Ej: C:\Users\...\Plex Media Server\Plug-in Support\Databases\com.plexapp.plugins.library.db"
                  value={plexDbInput}
                  onChange={(e) => setPlexDbInput(e.target.value)}
                />
              </div>
            )}

            {plexTestResult && (
              <div className="plex-test-result ok">{plexTestResult.message}</div>
            )}
            {plexTestErr && (
              <div className="plex-test-result err">{plexTestErr}</div>
            )}

            <div className="modal-actions-row">
              <button
                type="button"
                className="btn-modal-cancel"
                onClick={() => setShowPlexModal(false)}
              >
                Cancelar
              </button>
              <button
                type="button"
                className="btn-lastfm-sync secondary"
                disabled={plexTesting}
                onClick={handleTestPlexConnection}
              >
                {plexTesting ? "Probando..." : "Probar Conexión"}
              </button>
              <button
                type="button"
                className="btn-modal-save"
                disabled={plexSaving}
                onClick={handleSavePlexSettings}
              >
                {plexSaving ? "Guardando..." : "Guardar en SQLite"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Modal de confirmación para borrar base de datos */}
      {showClearConfirm && (
        <div className="pipeline-modal-backdrop">
          <div className="pipeline-modal-card danger-card">
            <div className="modal-top text-red">
              <AlertTriangle size={20} />
              <h3>¿Eliminar toda la base de datos de música?</h3>
            </div>
            <p className="modal-desc">
              Esta acción eliminará todas las canciones analizadas, descriptores DSP, embeddings neuronales y caché
              de proyecciones. No se puede deshacer.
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
                  onClearDatabase?.();
                }}
              >
                Sí, Eliminar Todo
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
