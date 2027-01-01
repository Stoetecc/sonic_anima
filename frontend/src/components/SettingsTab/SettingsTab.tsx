import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  Bot,
  CheckCircle2,
  Database,
  ExternalLink,
  FolderOpen,
  HardDrive,
  Monitor,
  Plug,
  RefreshCw,
  RotateCcw,
  Save,
  Search,
  Server,
  Settings,
  Sliders,
  Trash2,
  Volume2,
  X,
} from "lucide-react";
import { apiClient } from "../../api/client";
import {
  DiscoverDefaultView,
  LastFmSettingsResponse,
  LyricsSettingsResponse,
  PlexSettingsResponse,
  PlexSourceMode,
  PlexTestResponse,
  PresetType,
  ReanalysisPolicy,
  RecommendationSeedWindow,
  SettingsSectionId,
  StartupTabPolicy,
  SystemMetricsIntervalSec,
  TrazaSettingsResponse,
  TrazaTestResponse,
  VisualizerColorLensDefault,
} from "../../types";
import {
  formatLlmEndpointBadge,
  isSameLlmEndpoint,
  LlmEndpointPreset,
  LlmServerHostContext,
  loadSavedLlmEndpoints,
  normalizeLlmEndpointUrl,
  removeCustomLlmEndpoint,
  saveCustomLlmEndpoint,
} from "../../utils/llmEndpoints";
import { useUiPreferences } from "../../utils/uiPreferences";
import "./SettingsTab.css";

type NavTargetTab = "lyrics" | "discover" | "visualizer" | "analysis";

interface SettingsTabProps {
  initialSection?: SettingsSectionId;
  sectionNonce?: number;
  isBackendConnected: boolean;
  onNavigateToTab: (tab: NavTargetTab) => void;
}

interface ModuleRefBadge {
  label: string;
  tab?: NavTargetTab;
}

interface OptionRowProps {
  title: string;
  description: string;
  storage: "server" | "browser";
  modules: ModuleRefBadge[];
  stacked?: boolean;
  onNavigateToTab: (tab: NavTargetTab) => void;
  children: React.ReactNode;
}

const OptionRow: React.FC<OptionRowProps> = ({
  title,
  description,
  storage,
  modules,
  stacked = false,
  onNavigateToTab,
  children,
}) => (
  <div className={`settings-row ${stacked ? "is-stacked" : ""}`}>
    <div className="settings-row-meta">
      <div className="settings-row-title-line">
        <span className="settings-row-title">{title}</span>
        <span
          className={`settings-scope-badge ${storage}`}
          title={
            storage === "server"
              ? "Guardado en SQLite del servidor: compartido entre dispositivos de la red"
              : "Guardado en localStorage de este navegador"
          }
        >
          {storage === "server" ? <Database size={10} /> : <Monitor size={10} />}
          {storage === "server" ? "SQLite Servidor" : "Este Navegador"}
        </span>
      </div>
      <div className="settings-module-badges">
        {modules.map((m) =>
          m.tab ? (
            <button
              key={m.label}
              type="button"
              className="settings-module-chip"
              onClick={() => onNavigateToTab(m.tab!)}
              title={`Ir al módulo ${m.label}`}
            >
              <span>{m.label}</span>
              <ExternalLink size={9} />
            </button>
          ) : (
            <span key={m.label} className="settings-module-chip">
              {m.label}
            </span>
          )
        )}
      </div>
      <p className="settings-row-desc">{description}</p>
    </div>
    <div className="settings-row-control">{children}</div>
  </div>
);

interface ToggleSwitchProps {
  checked: boolean;
  onChange: (next: boolean) => void;
  labelOn?: string;
  labelOff?: string;
  ariaLabel: string;
}

const ToggleSwitch: React.FC<ToggleSwitchProps> = ({
  checked,
  onChange,
  labelOn = "Activado",
  labelOff = "Oculto",
  ariaLabel,
}) => (
  <button
    type="button"
    role="switch"
    aria-checked={checked}
    aria-label={ariaLabel}
    className="settings-switch"
    style={{ background: "transparent", border: "none", padding: 0 }}
    onClick={() => onChange(!checked)}
  >
    <span className={`settings-switch-track ${checked ? "on" : ""}`}>
      <span className="settings-switch-thumb" />
    </span>
    <span className="settings-switch-label">{checked ? labelOn : labelOff}</span>
  </button>
);

function matchesSearch(query: string, ...fields: string[]): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  const hay = fields.join(" ").toLowerCase();
  return q.split(/\s+/).every((part) => hay.includes(part));
}

export const SettingsTab: React.FC<SettingsTabProps> = ({
  initialSection = "all",
  sectionNonce = 0,
  isBackendConnected,
  onNavigateToTab,
}) => {
  const [prefs, updatePref, resetPrefs] = useUiPreferences();
  const [activeSection, setActiveSection] = useState<SettingsSectionId>(initialSection);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [banner, setBanner] = useState<{ kind: "ok" | "err" | "info"; text: string } | null>(null);

  useEffect(() => {
    setActiveSection(initialSection);
  }, [initialSection, sectionNonce]);

  // --- Estado Servidor: IA & LLM + Genius ---
  const [lyricsSettings, setLyricsSettings] = useState<LyricsSettingsResponse | null>(null);
  const [llmLoading, setLlmLoading] = useState<boolean>(false);
  const [llmSaving, setLlmSaving] = useState<boolean>(false);
  const [llmBackend, setLlmBackend] = useState<"auto" | "ollama">("ollama");
  const [llmUrlInput, setLlmUrlInput] = useState<string>("http://localhost:1234/v1");
  const [llmModelInput, setLlmModelInput] = useState<string>("");
  const [llmContextWindow, setLlmContextWindow] = useState<number>(32768);
  const [llmApiKeyInput, setLlmApiKeyInput] = useState<string>("");
  const [geniusTokenInput, setGeniusTokenInput] = useState<string>("");
  const [savedLlmEndpoints, setSavedLlmEndpoints] = useState<LlmEndpointPreset[]>(() =>
    loadSavedLlmEndpoints()
  );
  const [customEndpointLabel, setCustomEndpointLabel] = useState<string>("");

  const llmHostContext = useMemo<LlmServerHostContext>(
    () => ({
      backendHostIp: lyricsSettings?.backend_host_ip,
      backendHostname: lyricsSettings?.backend_hostname,
      extraEndpoints: lyricsSettings?.extra_llm_endpoints,
    }),
    [
      lyricsSettings?.backend_host_ip,
      lyricsSettings?.backend_hostname,
      lyricsSettings?.extra_llm_endpoints,
    ]
  );

  useEffect(() => {
    setSavedLlmEndpoints(loadSavedLlmEndpoints(llmHostContext));
  }, [llmHostContext]);

  // --- Estado Servidor: Carpeta Biblioteca ---
  const [folderInput, setFolderInput] = useState<string>(() => prefs.lastFolderPath);
  const [recentFolders, setRecentFolders] = useState<string[]>([]);
  const [savingFolder, setSavingFolder] = useState<boolean>(false);

  // --- Estado Servidor: Last.fm ---
  const [lastfmSettings, setLastfmSettings] = useState<LastFmSettingsResponse | null>(null);
  const [lastfmUserInput, setLastfmUserInput] = useState<string>("");
  const [lastfmKeyInput, setLastfmKeyInput] = useState<string>("");
  const [savingLastfm, setSavingLastfm] = useState<boolean>(false);
  const [lastfmMonthsDraft, setLastfmMonthsDraft] = useState<string>(() =>
    String(prefs.lastfmHistoryMonths)
  );

  // --- Estado Servidor: Plex ---
  const [plexSettings, setPlexSettings] = useState<PlexSettingsResponse | null>(null);
  const [plexModeInput, setPlexModeInput] = useState<PlexSourceMode>("api");
  const [plexUrlInput, setPlexUrlInput] = useState<string>("http://127.0.0.1:32400");
  const [plexTokenInput, setPlexTokenInput] = useState<string>("");
  const [plexDbInput, setPlexDbInput] = useState<string>("");
  const [plexTesting, setPlexTesting] = useState<boolean>(false);
  const [plexSaving, setPlexSaving] = useState<boolean>(false);
  const [plexTestResult, setPlexTestResult] = useState<PlexTestResponse | null>(null);
  const [plexTestErr, setPlexTestErr] = useState<string | null>(null);

  // --- Estado Servidor: Traza ---
  const [trazaSettings, setTrazaSettings] = useState<TrazaSettingsResponse | null>(null);
  const [trazaUrlInput, setTrazaUrlInput] = useState<string>("");
  const [trazaTokenInput, setTrazaTokenInput] = useState<string>("");
  const [trazaTesting, setTrazaTesting] = useState<boolean>(false);
  const [trazaSaving, setTrazaSaving] = useState<boolean>(false);
  const [trazaPushing, setTrazaPushing] = useState<boolean>(false);
  const [trazaTestResult, setTrazaTestResult] = useState<TrazaTestResponse | null>(null);
  const [trazaTestErr, setTrazaTestErr] = useState<string | null>(null);

  useEffect(() => {
    setLastfmMonthsDraft(String(prefs.lastfmHistoryMonths));
  }, [prefs.lastfmHistoryMonths]);

  const applyLyricsResponse = useCallback((res: LyricsSettingsResponse) => {
    setLyricsSettings(res);
    setLlmBackend(res.llm_backend === "auto" ? "auto" : "ollama");
    setLlmUrlInput(res.ollama_base_url || "http://localhost:1234/v1");
    setLlmModelInput(res.ollama_model || "");
    if (res.context_window) {
      setLlmContextWindow(res.context_window);
    }
  }, []);

  const loadAllServerSettings = useCallback(
    async (refreshLlmProbe: boolean = false) => {
      if (!isBackendConnected) return;
      setLlmLoading(true);
      try {
        const [lyrRes, foldersRes, lfmRes, plexRes, trazaRes] = await Promise.all([
          apiClient.getLyricsSettings(refreshLlmProbe),
          apiClient.fetchRecentFolders(),
          apiClient.fetchLastFmSetting(),
          apiClient.fetchPlexSettings(),
          apiClient.fetchTrazaSettings(),
        ]);
        applyLyricsResponse(lyrRes);
        setRecentFolders(foldersRes.recent_folders || []);
        if (foldersRes.last_folder_path) {
          setFolderInput(foldersRes.last_folder_path);
          updatePref("lastFolderPath", foldersRes.last_folder_path);
        }
        setLastfmSettings(lfmRes);
        setLastfmUserInput(lfmRes.username || "");
        setPlexSettings(plexRes);
        setPlexModeInput(plexRes.source_mode === "sqlite" ? "sqlite" : "api");
        setPlexUrlInput(plexRes.server_url || "http://127.0.0.1:32400");
        setPlexDbInput(plexRes.db_path || "");
        setTrazaSettings(trazaRes);
        setTrazaUrlInput(trazaRes.url || "");
      } catch (err) {
        setBanner({
          kind: "err",
          text:
            err instanceof Error
              ? `No se pudieron cargar algunos ajustes del servidor: ${err.message}`
              : "Error cargando ajustes del servidor.",
        });
      } finally {
        setLlmLoading(false);
      }
    },
    [applyLyricsResponse, isBackendConnected, updatePref]
  );

  useEffect(() => {
    void loadAllServerSettings(false);
  }, [loadAllServerSettings]);

  // --- Handlers Motor IA / LLM ---
  const handleSwitchLlmPreset = async (targetUrl: string) => {
    const clean = normalizeLlmEndpointUrl(targetUrl);
    if (!clean) return;
    setLlmUrlInput(clean);
    setLlmBackend("ollama");
    try {
      setLlmLoading(true);
      const updated = await apiClient.updateLyricsSettings({
        llm_backend: "ollama",
        ollama_base_url: clean,
      });
      applyLyricsResponse(updated);
      const nextCtx: LlmServerHostContext = {
        backendHostIp: updated.backend_host_ip,
        backendHostname: updated.backend_hostname,
        extraEndpoints: updated.extra_llm_endpoints,
      };
      setBanner({
        kind: updated.ollama_reachable ? "ok" : "info",
        text: updated.ollama_reachable
          ? `Conectado a ${formatLlmEndpointBadge(updated.ollama_base_url, nextCtx)} (${updated.ollama_available_models.length} modelos disponibles).`
          : `Endpoint cambiado a ${formatLlmEndpointBadge(updated.ollama_base_url, nextCtx)} (sin respuesta o sin modelos cargados).`,
      });
    } catch (err) {
      setBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "Error cambiando de servidor LLM.",
      });
    } finally {
      setLlmLoading(false);
    }
  };

  const handleSaveEndpointPreset = () => {
    const clean = normalizeLlmEndpointUrl(llmUrlInput);
    if (!clean) return;
    setLlmUrlInput(clean);
    setSavedLlmEndpoints(saveCustomLlmEndpoint(clean, customEndpointLabel, llmHostContext));
    setCustomEndpointLabel("");
  };

  const handleRemoveEndpointPreset = (url: string) => {
    setSavedLlmEndpoints(removeCustomLlmEndpoint(url, llmHostContext));
  };

  const handleImmediateLlmModelChange = async (newModel: string) => {
    setLlmModelInput(newModel);
    try {
      setLlmSaving(true);
      const updated = await apiClient.updateLyricsSettings({ ollama_model: newModel });
      applyLyricsResponse(updated);
      setBanner({
        kind: "ok",
        text: `Modelo LLM activo guardado: ${updated.ollama_model || newModel}`,
      });
    } catch (err) {
      setBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "Error guardando el modelo LLM activo.",
      });
    } finally {
      setLlmSaving(false);
    }
  };

  const handleImmediateLlmBackendChange = async (newBackend: "auto" | "ollama") => {
    setLlmBackend(newBackend);
    try {
      setLlmSaving(true);
      const updated = await apiClient.updateLyricsSettings({ llm_backend: newBackend });
      applyLyricsResponse(updated);
      setBanner({
        kind: "ok",
        text: `Política de servidor LLM guardada (${newBackend === "auto" ? "Automático" : "URL Explícita"}).`,
      });
    } catch (err) {
      setBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "Error guardando política del servidor LLM.",
      });
    } finally {
      setLlmSaving(false);
    }
  };

  const handleImmediateContextWindowChange = async (newCtx: number) => {
    setLlmContextWindow(newCtx);
    try {
      setLlmSaving(true);
      const updated = await apiClient.updateLyricsSettings({ context_window: newCtx });
      applyLyricsResponse(updated);
      setBanner({
        kind: "ok",
        text: `Ventana de contexto guardada: ${(updated.context_window ?? newCtx).toLocaleString("es-ES")} tokens.`,
      });
    } catch (err) {
      setBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "Error guardando ventana de contexto.",
      });
    } finally {
      setLlmSaving(false);
    }
  };

  const handleSaveLlmSettings = async () => {
    try {
      setLlmSaving(true);
      const payload: {
        llm_backend: "auto" | "ollama";
        ollama_base_url: string;
        ollama_model: string;
        context_window: number;
        llm_api_key?: string;
      } = {
        llm_backend: llmBackend,
        ollama_base_url: normalizeLlmEndpointUrl(llmUrlInput) || llmUrlInput.trim(),
        ollama_model: llmModelInput.trim(),
        context_window: llmContextWindow,
      };
      if (llmApiKeyInput.trim()) {
        payload.llm_api_key = llmApiKeyInput.trim();
      }
      const updated = await apiClient.updateLyricsSettings(payload);
      applyLyricsResponse(updated);
      if (llmApiKeyInput.trim()) setLlmApiKeyInput("");
      setBanner({
        kind: "ok",
        text: "Configuración de Motor IA / LM Studio guardada en SQLite.",
      });
    } catch (err) {
      setBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "Error guardando configuración de IA.",
      });
    } finally {
      setLlmSaving(false);
    }
  };

  const handleClearLlmApiKey = async () => {
    try {
      setLlmSaving(true);
      const updated = await apiClient.updateLyricsSettings({ llm_api_key: "" });
      applyLyricsResponse(updated);
      setLlmApiKeyInput("");
      setBanner({ kind: "info", text: "API Key de LM Studio eliminada." });
    } catch (err) {
      setBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "No se pudo eliminar la API Key.",
      });
    } finally {
      setLlmSaving(false);
    }
  };

  // --- Handlers Carpeta Biblioteca ---
  const handleSaveFolder = async (overridePath?: string) => {
    const target = (overridePath ?? folderInput).trim();
    if (!target) return;
    try {
      setSavingFolder(true);
      const res = await apiClient.saveLastFolder(target);
      setFolderInput(res.last_folder_path || target);
      setRecentFolders(res.recent_folders || []);
      updatePref("lastFolderPath", res.last_folder_path || target);
      setBanner({
        kind: "ok",
        text: `Carpeta raíz de biblioteca guardada: ${res.last_folder_path || target}`,
      });
    } catch (err) {
      setBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "No se pudo guardar la ruta de la biblioteca.",
      });
    } finally {
      setSavingFolder(false);
    }
  };

  // --- Handlers Last.fm ---
  const handleSaveLastfm = async () => {
    const payload: { api_key?: string; username?: string } = {
      username: lastfmUserInput.trim(),
    };
    if (lastfmKeyInput.trim()) {
      payload.api_key = lastfmKeyInput.trim();
    }
    try {
      setSavingLastfm(true);
      const updated = await apiClient.updateLastFmSetting(payload);
      setLastfmSettings(updated);
      setLastfmUserInput(updated.username || "");
      setLastfmKeyInput("");
      setBanner({ kind: "ok", text: "Configuración de Last.fm guardada en SQLite." });
    } catch (err) {
      setBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "Error guardando configuración de Last.fm.",
      });
    } finally {
      setSavingLastfm(false);
    }
  };

  const handleClearLastfmKey = async () => {
    try {
      setSavingLastfm(true);
      const updated = await apiClient.updateLastFmSetting({ api_key: "" });
      setLastfmSettings(updated);
      setLastfmKeyInput("");
      setBanner({ kind: "info", text: "API Key de Last.fm eliminada." });
    } catch (err) {
      setBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "No se pudo eliminar la API Key de Last.fm.",
      });
    } finally {
      setSavingLastfm(false);
    }
  };

  // --- Handlers Plex ---
  const handleTestPlex = async () => {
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
    } catch (err) {
      setPlexTestErr(err instanceof Error ? err.message : "No se pudo conectar con Plex.");
    } finally {
      setPlexTesting(false);
    }
  };

  const handleSavePlex = async () => {
    try {
      setPlexSaving(true);
      setPlexTestErr(null);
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
      setPlexTokenInput("");
      setBanner({ kind: "ok", text: "Configuración de Plex guardada en SQLite." });
    } catch (err) {
      setPlexTestErr(
        err instanceof Error ? err.message : "Error guardando configuración de Plex."
      );
    } finally {
      setPlexSaving(false);
    }
  };

  const handleClearPlexToken = async () => {
    try {
      setPlexSaving(true);
      const updated = await apiClient.updatePlexSettings({ token: "" });
      setPlexSettings(updated);
      setPlexTokenInput("");
      setBanner({ kind: "info", text: "X-Plex-Token eliminado de SQLite." });
    } catch (err) {
      setBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "No se pudo eliminar el X-Plex-Token.",
      });
    } finally {
      setPlexSaving(false);
    }
  };

  // --- Handlers Genius ---
  const handleSaveGeniusToken = async () => {
    if (!geniusTokenInput.trim()) return;
    try {
      setLlmSaving(true);
      const updated = await apiClient.updateLyricsSettings({
        genius_access_token: geniusTokenInput.trim(),
      });
      applyLyricsResponse(updated);
      setGeniusTokenInput("");
      setBanner({ kind: "ok", text: "Token de Genius API guardado en SQLite." });
    } catch (err) {
      setBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "Error guardando token de Genius.",
      });
    } finally {
      setLlmSaving(false);
    }
  };

  const handleClearGeniusToken = async () => {
    try {
      setLlmSaving(true);
      const updated = await apiClient.updateLyricsSettings({ genius_access_token: "" });
      applyLyricsResponse(updated);
      setGeniusTokenInput("");
      setBanner({ kind: "info", text: "Token de Genius API eliminado." });
    } catch (err) {
      setBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "Error eliminando token de Genius.",
      });
    } finally {
      setLlmSaving(false);
    }
  };

  // --- Handlers Traza ---
  const handleTestTraza = async () => {
    try {
      setTrazaTesting(true);
      setTrazaTestResult(null);
      setTrazaTestErr(null);
      const res = await apiClient.testTrazaConnection({
        url: trazaUrlInput.trim() || undefined,
        token: trazaTokenInput.trim() || undefined,
      });
      setTrazaTestResult(res);
    } catch (err) {
      setTrazaTestErr(err instanceof Error ? err.message : "No se pudo conectar con Traza.");
    } finally {
      setTrazaTesting(false);
    }
  };

  const handleSaveTraza = async () => {
    try {
      setTrazaSaving(true);
      setTrazaTestErr(null);
      const payload: { url?: string; token?: string } = {
        url: trazaUrlInput.trim(),
      };
      if (trazaTokenInput.trim()) {
        payload.token = trazaTokenInput.trim();
      }
      const updated = await apiClient.updateTrazaSettings(payload);
      setTrazaSettings(updated);
      setTrazaTokenInput("");
      setBanner({ kind: "ok", text: "Configuración de Traza guardada en SQLite." });
    } catch (err) {
      setTrazaTestErr(err instanceof Error ? err.message : "Error guardando Traza.");
    } finally {
      setTrazaSaving(false);
    }
  };

  const handlePushFeaturesToTraza = async (forceAll: boolean) => {
    try {
      setTrazaPushing(true);
      setTrazaTestErr(null);
      const res = await apiClient.pushFeaturesToTraza(forceAll);
      const refreshed = await apiClient.fetchTrazaSettings();
      setTrazaSettings(refreshed);
      setBanner({
        kind: "ok",
        text: `Traza actualizada: ${res.matched}/${res.sent} pistas sincronizadas (${res.unmatched} sin coincidencia).`,
      });
    } catch (err) {
      setTrazaTestErr(err instanceof Error ? err.message : "Error enviando features a Traza.");
    } finally {
      setTrazaPushing(false);
    }
  };

  // Filtrado por búsqueda instantánea
  const visibility = useMemo(() => {
    const q = searchQuery;

    // 1. Interfaz
    const ifaceRows = {
      metricsVisible: matchesSearch(
        q,
        "mostrar telemetría cabecera barra superior cpu ram vram gpu global"
      ),
      metricsInterval: matchesSearch(
        q,
        "intervalo refresco telemetría 1s 3s 5s polling red servidor global"
      ),
      metricsUnit: matchesSearch(
        q,
        "unidad memoria ram vram gb libres porcentaje % toggle cabecera"
      ),
      metricsPctMode: matchesSearch(
        q,
        "porcentaje uso libre cálculo ram vram cabecera"
      ),
      metricsTemp: matchesSearch(
        q,
        "temperatura gpu grados celsius °c rtx nvidia cabecera"
      ),
      startupTab: matchesSearch(
        q,
        "pestaña inicial arranque abrir aplicación lírica descubrimiento constelaciones procesamiento"
      ),
      volume: matchesSearch(
        q,
        "volumen maestro reproductor audio preview descubrimiento constelaciones"
      ),
    };
    const ifaceCount = Object.values(ifaceRows).filter(Boolean).length;

    // 2. Motor IA
    const aiRows = {
      backendMode: matchesSearch(
        q,
        "motor llm preferido ollama lm studio automático localhost lírica taxonomía asesor ia"
      ),
      endpointUrl: matchesSearch(
        q,
        "url servidor llm endpoint lm studio ollama lan 1234 presets accesos rápidos"
      ),
      model: matchesSearch(
        q,
        "modelo generativo qwen llm chatbot rag lírica álbumes taxonomía asesor ia"
      ),
      contextWindow: matchesSearch(
        q,
        "ventana contexto tokens 16k 32k 64k 128k 256k vram álbumes"
      ),
      apiKey: matchesSearch(
        q,
        "api key lm studio openai autenticación bearer token llm"
      ),
    };
    const aiCount = Object.values(aiRows).filter(Boolean).length;

    // 3. Integraciones
    const integRows = {
      folder: matchesSearch(
        q,
        "carpeta raíz biblioteca música flac mp3 wav nas smb ruta procesamiento"
      ),
      lastfm: matchesSearch(
        q,
        "lastfm last.fm scrobbles usuario api key historial meses descubrimiento"
      ),
      traza: matchesSearch(
        q,
        "traza fuente canónica scrobbles features ia bpm energia mood token"
      ),
      plex: matchesSearch(
        q,
        "plex media server estrellas rating 5★ token sqlite api http"
      ),
      genius: matchesSearch(
        q,
        "genius api token letras búsqueda asistida lírica"
      ),
    };
    const integCount = Object.values(integRows).filter(Boolean).length;

    // 4. Valores por defecto de módulos
    const modRows = {
      discoverView: matchesSearch(
        q,
        "descubrimiento vista inicial librería externas novedades wishlist"
      ),
      discoverWindow: matchesSearch(
        q,
        "descubrimiento ventana temporal semilla días meses historial plex favoritas"
      ),
      discoverSocial: matchesSearch(
        q,
        "descubrimiento balance híbrido acústico mert clap grafo social last.fm"
      ),
      visSpatial: matchesSearch(
        q,
        "constelaciones 3d proyección espacial umap manual ejes"
      ),
      visLens: matchesSearch(
        q,
        "constelaciones lente color macro-género tema lírico mapa calor cuarta dimensión"
      ),
      visHdbscan: matchesSearch(
        q,
        "constelaciones hdbscan clusters agrupación automática inicio"
      ),
      visHud: matchesSearch(
        q,
        "constelaciones hud rangos numéricos ejes x y z"
      ),
      visAxesPos: matchesSearch(
        q,
        "constelaciones posición ejes 3d marco exterior origen central"
      ),
      pipePreset: matchesSearch(
        q,
        "procesamiento pipeline perfil análisis acústico deep fast gpu cpu"
      ),
      pipePolicy: matchesSearch(
        q,
        "procesamiento pipeline política re-análisis mejorar calidad nuevas"
      ),
      pipeStages: matchesSearch(
        q,
        "procesamiento pipeline fases etapas musicbrainz lastfm plex proyecciones barrido rag letras llm"
      ),
    };
    const modCount = Object.values(modRows).filter(Boolean).length;

    return {
      ifaceRows,
      ifaceCount,
      aiRows,
      aiCount,
      integRows,
      integCount,
      modRows,
      modCount,
      totalCount: ifaceCount + aiCount + integCount + modCount,
    };
  }, [searchQuery]);

  const showSection = (id: Exclude<SettingsSectionId, "all">, count: number): boolean => {
    if (count === 0) return false;
    return activeSection === "all" || activeSection === id;
  };

  const navItems: Array<{
    id: SettingsSectionId;
    label: string;
    icon: React.ReactNode;
    count: number;
  }> = [
    {
      id: "all",
      label: "Todas las categorías",
      icon: <Settings size={15} />,
      count: visibility.totalCount,
    },
    {
      id: "interface",
      label: "Interfaz & Telemetría",
      icon: <Sliders size={15} />,
      count: visibility.ifaceCount,
    },
    {
      id: "ai_llm",
      label: "Motor IA & LLM",
      icon: <Bot size={15} />,
      count: visibility.aiCount,
    },
    {
      id: "integrations",
      label: "Biblioteca & APIs",
      icon: <Plug size={15} />,
      count: visibility.integCount,
    },
    {
      id: "module_defaults",
      label: "Defaults de Módulos",
      icon: <Activity size={15} />,
      count: visibility.modCount,
    },
  ];

  const vramFreeText =
    lyricsSettings?.vram_telemetry &&
    typeof lyricsSettings.vram_telemetry.vram_free_mb === "number" &&
    typeof lyricsSettings.vram_telemetry.vram_total_mb === "number"
      ? `${(lyricsSettings.vram_telemetry.vram_free_mb / 1024).toFixed(1)} / ${(
          lyricsSettings.vram_telemetry.vram_total_mb / 1024
        ).toFixed(1)} GB libres`
      : null;

  return (
    <div className="settings-tab-shell">
      <header className="settings-top-header">
        <div className="settings-title-group">
          <div className="settings-title-icon" aria-hidden="true">
            <Settings size={18} />
          </div>
          <div>
            <h2>Opciones y Configuración Central</h2>
            <p className="settings-subtitle">
              Congrega ajustes globales, credenciales e iniciales por módulo. Cada opción indica dónde
              se guarda y a qué pestañas afecta (<em>Experimentos</em> conserva sus controles propios).
            </p>
          </div>
        </div>

        <div className="settings-header-right">
          <div className="settings-search-box">
            <Search size={14} className="settings-search-icon" />
            <input
              type="text"
              className="settings-search-input"
              placeholder="Buscar ajuste o módulo (Plex, VRAM, LLM...)"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              aria-label="Buscar en opciones"
            />
            {searchQuery && (
              <button
                type="button"
                className="settings-search-clear"
                onClick={() => setSearchQuery("")}
                title="Limpiar búsqueda"
                aria-label="Limpiar búsqueda"
              >
                <X size={13} />
              </button>
            )}
          </div>

          <button
            type="button"
            className="settings-btn"
            onClick={() => void loadAllServerSettings(true)}
            disabled={!isBackendConnected || llmLoading}
            title="Volver a leer la configuración del servidor y probar conexión LLM"
          >
            <RefreshCw size={14} className={llmLoading ? "animate-spin" : ""} />
            <span>Refrescar servidor</span>
          </button>
        </div>
      </header>

      <div className="settings-body-layout">
        <aside className="settings-sidebar" aria-label="Categorías de opciones">
          <nav className="settings-nav-list">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`settings-nav-btn ${activeSection === item.id ? "active" : ""}`}
                onClick={() => setActiveSection(item.id)}
              >
                <span className="settings-nav-btn-left">
                  {item.icon}
                  <span>{item.label}</span>
                </span>
                <span className="settings-nav-count">{item.count}</span>
              </button>
            ))}
          </nav>

          <div className="settings-legend-box">
            <div className="settings-legend-title">Dónde persiste cada ajuste</div>
            <div className="settings-legend-item">
              <span className="settings-scope-badge server" style={{ alignSelf: "flex-start" }}>
                <Database size={10} />
                SQLite Servidor
              </span>
              <span>Compartido entre todos los clientes (PC local, LAN y VPN).</span>
            </div>
            <div className="settings-legend-item">
              <span className="settings-scope-badge browser" style={{ alignSelf: "flex-start" }}>
                <Monitor size={10} />
                Este Navegador
              </span>
              <span>Preferencia visual o de arranque guardada en este navegador.</span>
            </div>
          </div>
        </aside>

        <div className="settings-content-scroll">
          {banner && (
            <div
              className={`settings-banner ${
                banner.kind === "err" ? "is-error" : banner.kind === "ok" ? "is-ok" : ""
              }`}
              role="status"
            >
              <span>{banner.text}</span>
              <button
                type="button"
                className="settings-search-clear"
                style={{ position: "static" }}
                onClick={() => setBanner(null)}
                aria-label="Cerrar aviso"
              >
                <X size={14} />
              </button>
            </div>
          )}

          {visibility.totalCount === 0 && (
            <div className="settings-empty-search">
              No se encontraron opciones que coincidan con «{searchQuery}».
            </div>
          )}

          {/* SECCIÓN 1: INTERFAZ, AUDIO & TELEMETRÍA SUPERIOR */}
          {showSection("interface", visibility.ifaceCount) && (
            <section className="settings-section-card" aria-labelledby="sec-interface-title">
              <div className="settings-section-header">
                <div className="settings-section-title-wrap">
                  <Sliders size={18} className="settings-section-icon" />
                  <div>
                    <h3 id="sec-interface-title">1. Interfaz, Audio &amp; Telemetría Superior</h3>
                    <p className="settings-section-desc">
                      Controla los indicadores de hardware del servidor en la cabecera permanente, la
                      pestaña inicial al abrir la app y el volumen compartido.
                    </p>
                  </div>
                </div>
                <div className="settings-section-actions">
                  <button
                    type="button"
                    className="settings-btn"
                    onClick={() => {
                      resetPrefs("interface");
                      setBanner({
                        kind: "info",
                        text: "Ajustes de interfaz y telemetría restaurados a sus valores iniciales.",
                      });
                    }}
                    title="Restaurar solo los ajustes de interfaz de este navegador"
                  >
                    <RotateCcw size={13} />
                    <span>Restaurar interfaz</span>
                  </button>
                </div>
              </div>

              <div className="settings-rows-list">
                {visibility.ifaceRows.metricsVisible && (
                  <OptionRow
                    title="Mostrar barra de telemetría en la cabecera"
                    description="Muestra CPU, RAM, VRAM y GPU del servidor de forma permanente arriba a la derecha. Si se desactiva, se detienen las peticiones periódicas de telemetría."
                    storage="browser"
                    modules={[{ label: "Cabecera Global" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <ToggleSwitch
                      checked={prefs.sysMetricsVisible}
                      onChange={(val) => updatePref("sysMetricsVisible", val)}
                      labelOn="Visible"
                      labelOff="Oculta"
                      ariaLabel="Mostrar barra de telemetría en la cabecera"
                    />
                  </OptionRow>
                )}

                {visibility.ifaceRows.metricsInterval && (
                  <OptionRow
                    title="Intervalo de actualización de telemetría"
                    description="Frecuencia con la que la cabecera consulta /api/system/metrics mientras la pestaña está visible. En 3s consume ~0,25 KB/s (~0,9 MB/hora)."
                    storage="browser"
                    modules={[{ label: "Cabecera Global" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-segmented" role="group" aria-label="Intervalo de refresco">
                      {([1, 3, 5] as SystemMetricsIntervalSec[]).map((sec) => (
                        <button
                          key={sec}
                          type="button"
                          className={`settings-seg-btn ${
                            prefs.sysMetricsIntervalSec === sec ? "active" : ""
                          }`}
                          onClick={() => updatePref("sysMetricsIntervalSec", sec)}
                        >
                          {sec}s
                        </button>
                      ))}
                    </div>
                  </OptionRow>
                )}

                {visibility.ifaceRows.metricsUnit && (
                  <OptionRow
                    title="Unidad de memoria RAM y VRAM en cabecera"
                    description="Elige entre mostrar los GB libres disponibles o el porcentaje (%) de memoria. También puedes alternarlo directamente haciendo clic sobre RAM o VRAM en la barra superior."
                    storage="browser"
                    modules={[{ label: "Cabecera Global" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-segmented" role="group" aria-label="Unidad RAM y VRAM">
                      <button
                        type="button"
                        className={`settings-seg-btn ${
                          prefs.sysMetricsMemUnit === "gb" ? "active" : ""
                        }`}
                        onClick={() => updatePref("sysMetricsMemUnit", "gb")}
                      >
                        GB libres
                      </button>
                      <button
                        type="button"
                        className={`settings-seg-btn ${
                          prefs.sysMetricsMemUnit === "pct" ? "active" : ""
                        }`}
                        onClick={() => updatePref("sysMetricsMemUnit", "pct")}
                      >
                        Porcentaje (%)
                      </button>
                    </div>
                  </OptionRow>
                )}

                {visibility.ifaceRows.metricsPctMode && (
                  <OptionRow
                    title="Sentido del porcentaje (%) en RAM y VRAM"
                    description="Define si el modo porcentaje muestra el % actualmente ocupado (carga, ej. 68%) o el % todavía libre (ej. 32% lib)."
                    storage="browser"
                    modules={[{ label: "Cabecera Global" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-segmented" role="group" aria-label="Modo porcentaje">
                      <button
                        type="button"
                        className={`settings-seg-btn ${
                          prefs.sysMetricsPctMode === "used" ? "active" : ""
                        }`}
                        onClick={() => updatePref("sysMetricsPctMode", "used")}
                      >
                        % en uso
                      </button>
                      <button
                        type="button"
                        className={`settings-seg-btn ${
                          prefs.sysMetricsPctMode === "free" ? "active" : ""
                        }`}
                        onClick={() => updatePref("sysMetricsPctMode", "free")}
                      >
                        % libre
                      </button>
                    </div>
                  </OptionRow>
                )}

                {visibility.ifaceRows.metricsTemp && (
                  <OptionRow
                    title="Mostrar temperatura de GPU (°C)"
                    description="Añade la temperatura del núcleo GPU NVIDIA junto al porcentaje de uso en la barra superior (cuando NVML la reporta)."
                    storage="browser"
                    modules={[{ label: "Cabecera Global" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <ToggleSwitch
                      checked={prefs.sysMetricsShowGpuTemp}
                      onChange={(val) => updatePref("sysMetricsShowGpuTemp", val)}
                      labelOn="Mostrar °C"
                      labelOff="Solo %"
                      ariaLabel="Mostrar temperatura de GPU"
                    />
                  </OptionRow>
                )}

                {visibility.ifaceRows.startupTab && (
                  <OptionRow
                    title="Pestaña inicial al abrir Sonic Anima"
                    description="Determina qué sección se abre por defecto al cargar la aplicación en este navegador (si no eliges 'Recordar última abierta', siempre iniciará en la pestaña elegida)."
                    storage="browser"
                    modules={[
                      { label: "Lírica & Chatbot", tab: "lyrics" },
                      { label: "Descubrimiento", tab: "discover" },
                      { label: "Constelaciones", tab: "visualizer" },
                      { label: "Procesamiento", tab: "analysis" },
                    ]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <select
                      className="settings-select"
                      value={prefs.startupTabPolicy}
                      onChange={(e) =>
                        updatePref("startupTabPolicy", e.target.value as StartupTabPolicy)
                      }
                      aria-label="Pestaña inicial al abrir Sonic Anima"
                    >
                      <option value="last">Recordar última pestaña abierta</option>
                      <option value="lyrics">Lírica, Temas &amp; Chatbot IA</option>
                      <option value="discover">Descubrimiento &amp; Last.fm</option>
                      <option value="visualizer">Constelaciones 3D</option>
                      <option value="analysis">Procesamiento</option>
                    </select>
                  </OptionRow>
                )}

                {visibility.ifaceRows.volume && (
                  <OptionRow
                    title="Volumen maestro de reproductores"
                    description="Volumen inicial y compartido entre el reproductor de pistas de Constelaciones y el mini-player de previews en Descubrimiento."
                    storage="browser"
                    modules={[
                      { label: "Constelaciones 3D", tab: "visualizer" },
                      { label: "Descubrimiento", tab: "discover" },
                    ]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-range-wrap">
                      <Volume2 size={15} className="settings-section-icon" />
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.02}
                        value={prefs.playerVolume}
                        onChange={(e) => updatePref("playerVolume", Number(e.target.value))}
                        className="settings-range"
                        aria-label="Volumen maestro de reproductores"
                      />
                      <span className="settings-range-val">
                        {Math.round(prefs.playerVolume * 100)}%
                      </span>
                    </div>
                  </OptionRow>
                )}
              </div>
            </section>
          )}

          {/* SECCIÓN 2: MOTOR IA & SERVIDOR LLM */}
          {showSection("ai_llm", visibility.aiCount) && (
            <section className="settings-section-card" aria-labelledby="sec-ai-title">
              <div className="settings-section-header">
                <div className="settings-section-title-wrap">
                  <Bot size={18} className="settings-section-icon" />
                  <div>
                    <h3 id="sec-ai-title">2. Motor IA &amp; Servidor LLM (LM Studio / Ollama)</h3>
                    <p className="settings-section-desc">
                      Conexión central al LLM local o en LAN usada por el Chatbot RAG, análisis lírico,
                      taxonomía jerárquica de géneros y Asesor IA de Descubrimiento.
                    </p>
                  </div>
                </div>
                <div className="settings-section-actions">
                  <button
                    type="button"
                    className="settings-btn"
                    onClick={() => void loadAllServerSettings(true)}
                    disabled={!isBackendConnected || llmLoading}
                  >
                    <RefreshCw size={13} className={llmLoading ? "animate-spin" : ""} />
                    <span>Probar conexión</span>
                  </button>
                  <button
                    type="button"
                    className="settings-btn primary"
                    onClick={() => void handleSaveLlmSettings()}
                    disabled={!isBackendConnected || llmSaving}
                  >
                    <Save size={13} />
                    <span>{llmSaving ? "Guardando..." : "Guardar configuración IA"}</span>
                  </button>
                </div>
              </div>

              <div className="settings-status-strip">
                <div className="settings-kpi-inline">
                  <span
                    className={`settings-status-pill ${
                      lyricsSettings?.ollama_reachable ? "ok" : "off"
                    }`}
                  >
                    {lyricsSettings?.ollama_reachable
                      ? `Conectado · ${formatLlmEndpointBadge(lyricsSettings.ollama_base_url, llmHostContext)}`
                      : `Sin respuesta · ${formatLlmEndpointBadge(
                          lyricsSettings?.ollama_base_url || llmUrlInput,
                          llmHostContext
                        )}`}
                  </span>
                  <span className="settings-status-pill">
                    Modelos detectados: {lyricsSettings?.ollama_available_models?.length ?? 0}
                  </span>
                  {lyricsSettings?.backend_host_ip && (
                    <span className="settings-status-pill">
                      Backend: {lyricsSettings.backend_hostname || "Host"} ({lyricsSettings.backend_host_ip})
                    </span>
                  )}
                  {vramFreeText && (
                    <span className="settings-status-pill">VRAM GPU: {vramFreeText}</span>
                  )}
                </div>
              </div>

              <div className="settings-rows-list">
                {visibility.aiRows.backendMode && (
                  <OptionRow
                    title="Política de resolución del servidor LLM"
                    description="En 'URL Explícita' usa exactamente el endpoint indicado (ideal para apuntar a un servidor LLM en tu LAN, p. ej. http://192.168.1.100:1234/v1). En 'Automático' intenta localhost como respaldo si falla la URL."
                    storage="server"
                    modules={[
                      { label: "Lírica & Chatbot RAG", tab: "lyrics" },
                      { label: "Asesor IA", tab: "discover" },
                      { label: "Taxonomía Géneros", tab: "analysis" },
                    ]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <select
                      className="settings-select"
                      value={llmBackend}
                      onChange={(e) =>
                        void handleImmediateLlmBackendChange(e.target.value as "auto" | "ollama")
                      }
                      disabled={!isBackendConnected || llmSaving}
                    >
                      <option value="ollama">URL Explícita (Local o LAN)</option>
                      <option value="auto">Automático (Fallback a localhost)</option>
                    </select>
                  </OptionRow>
                )}

                {visibility.aiRows.endpointUrl && (
                  <OptionRow
                    title="URL del servidor OpenAI-compatible (LM Studio / Ollama)"
                    description={
                      lyricsSettings?.backend_host_ip
                        ? `Dirección base de la API (/v1) resuelta desde el backend en ${
                            lyricsSettings.backend_hostname || "Host"
                          } (${
                            lyricsSettings.backend_host_ip
                          }): «localhost» apunta a ese equipo. Usa los accesos rápidos para alternar entre el propio servidor y otros equipos de la LAN o guarda nuevos presets.`
                        : "Dirección base de la API (/v1) resuelta desde el equipo donde corre el backend de Sonic Anima: «localhost» apunta a ese servidor. Usa los accesos rápidos para alternar entre equipos de la LAN o guarda nuevos presets."
                    }
                    storage="server"
                    modules={[
                      { label: "Lírica & Chatbot RAG", tab: "lyrics" },
                      { label: "Asesor IA", tab: "discover" },
                      { label: "Taxonomía Géneros", tab: "analysis" },
                    ]}
                    stacked
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-chips-wrap">
                      <input
                        type="text"
                        className="settings-input settings-input-wide"
                        value={llmUrlInput}
                        onChange={(e) => setLlmUrlInput(e.target.value)}
                        placeholder="Ej: http://localhost:1234/v1 o http://192.168.1.100:1234/v1"
                      />
                      {normalizeLlmEndpointUrl(llmUrlInput) &&
                        !savedLlmEndpoints.some((ep) =>
                          isSameLlmEndpoint(ep.url, llmUrlInput)
                        ) && (
                          <>
                            <input
                              type="text"
                              className="settings-input"
                              style={{ minWidth: 150 }}
                              value={customEndpointLabel}
                              onChange={(e) => setCustomEndpointLabel(e.target.value)}
                              placeholder="Etiqueta opcional..."
                            />
                            <button
                              type="button"
                              className="settings-btn"
                              onClick={handleSaveEndpointPreset}
                            >
                              + Guardar acceso rápido
                            </button>
                          </>
                        )}
                    </div>
                    <div className="settings-chips-wrap">
                      {savedLlmEndpoints.map((ep) => {
                        const active = isSameLlmEndpoint(ep.url, llmUrlInput);
                        return (
                          <span
                            key={ep.url}
                            className={`settings-preset-chip ${active ? "active" : ""}`}
                          >
                            <button
                              type="button"
                              className="settings-preset-chip-btn"
                              onClick={() => void handleSwitchLlmPreset(ep.url)}
                              disabled={!isBackendConnected || llmLoading}
                              title={`Conectar a ${ep.url}`}
                            >
                              {ep.label} ({ep.url})
                            </button>
                            {!ep.builtin && (
                              <button
                                type="button"
                                className="settings-preset-chip-del"
                                onClick={() => handleRemoveEndpointPreset(ep.url)}
                                title={`Eliminar preset ${ep.label}`}
                                aria-label={`Eliminar preset ${ep.label}`}
                              >
                                <X size={11} />
                              </button>
                            )}
                          </span>
                        );
                      })}
                    </div>
                  </OptionRow>
                )}

                {visibility.aiRows.model && (
                  <OptionRow
                    title="Modelo generativo activo"
                    description="Modelo por defecto para el Chatbot RAG, etiquetado temático, taxonomía de géneros y briefings de descubrimiento (sin heurísticas de respaldo silenciosas)."
                    storage="server"
                    modules={[
                      { label: "Lírica & Chatbot RAG", tab: "lyrics" },
                      { label: "Asesor IA", tab: "discover" },
                      { label: "Taxonomía Géneros", tab: "analysis" },
                    ]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    {(lyricsSettings?.ollama_available_models?.length ?? 0) > 0 ? (
                      <select
                        className="settings-select"
                        value={llmModelInput}
                        onChange={(e) => void handleImmediateLlmModelChange(e.target.value)}
                        disabled={!isBackendConnected || llmSaving}
                      >
                        {lyricsSettings!.ollama_available_models.map((m) => (
                          <option key={m} value={m}>
                            {m}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        type="text"
                        className="settings-input"
                        value={llmModelInput}
                        onChange={(e) => setLlmModelInput(e.target.value)}
                        placeholder="Ej: qwen/qwen4-35b-a3b"
                      />
                    )}
                  </OptionRow>
                )}

                {visibility.aiRows.contextWindow && (
                  <OptionRow
                    title="Ventana de contexto declarada (tokens)"
                    description="Ajusta el límite de contexto enviado en prompts largos (especialmente análisis narrativo de álbumes completos y consultas RAG con muchas letras). En GPU de 12 GB VRAM se recomienda 32.768."
                    storage="server"
                    modules={[
                      { label: "Lírica & Chatbot RAG", tab: "lyrics" },
                      { label: "Taxonomía Géneros", tab: "analysis" },
                    ]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <select
                      className="settings-select"
                      value={llmContextWindow}
                      onChange={(e) => void handleImmediateContextWindowChange(Number(e.target.value))}
                      disabled={!isBackendConnected || llmSaving}
                    >
                      <option value={16384}>16.384 tokens</option>
                      <option value={32768}>32.768 tokens (Óptimo 12 GB VRAM)</option>
                      <option value={65536}>65.536 tokens (Álbumes extensos)</option>
                      <option value={131072}>131.072 tokens</option>
                      <option value={262144}>262.144 tokens</option>
                    </select>
                  </OptionRow>
                )}

                {visibility.aiRows.apiKey && (
                  <OptionRow
                    title="API Key de LM Studio / Servidor OpenAI (Opcional)"
                    description="Solo necesaria si tu servidor LM Studio o proxy LAN exige autenticación Bearer. Dejar vacío en guardado para conservar la clave actual."
                    storage="server"
                    modules={[
                      { label: "Lírica & Chatbot RAG", tab: "lyrics" },
                      { label: "Asesor IA", tab: "discover" },
                    ]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <span
                      className={`settings-status-pill ${
                        lyricsSettings?.has_llm_api_key ? "ok" : ""
                      }`}
                    >
                      {lyricsSettings?.has_llm_api_key
                        ? lyricsSettings.llm_api_key_masked || "Configurada"
                        : "Sin autenticación"}
                    </span>
                    <input
                      type="password"
                      className="settings-input"
                      value={llmApiKeyInput}
                      onChange={(e) => setLlmApiKeyInput(e.target.value)}
                      placeholder={
                        lyricsSettings?.has_llm_api_key
                          ? "Pegar nueva para reemplazar..."
                          : "Opcional (ej. sk-lm-...)"
                      }
                    />
                    {lyricsSettings?.has_llm_api_key && (
                      <button
                        type="button"
                        className="settings-btn danger-subtle"
                        onClick={() => void handleClearLlmApiKey()}
                        disabled={llmSaving}
                      >
                        <Trash2 size={13} />
                        <span>Limpiar</span>
                      </button>
                    )}
                  </OptionRow>
                )}
              </div>
            </section>
          )}

          {/* SECCIÓN 3: BIBLIOTECA & INTEGRACIONES EXTERNAS */}
          {showSection("integrations", visibility.integCount) && (
            <section className="settings-section-card" aria-labelledby="sec-integ-title">
              <div className="settings-section-header">
                <div className="settings-section-title-wrap">
                  <Plug size={18} className="settings-section-icon" />
                  <div>
                    <h3 id="sec-integ-title">3. Biblioteca &amp; Integraciones Externas</h3>
                    <p className="settings-section-desc">
                      Rutas de disco/NAS y credenciales de Last.fm, Plex Media Server y Genius API
                      almacenadas en el servidor.
                    </p>
                  </div>
                </div>
              </div>

              <div className="settings-rows-list">
                {visibility.integRows.folder && (
                  <OptionRow
                    title="Carpeta raíz de la biblioteca musical"
                    description="Ruta local o de red (SMB/NAS) que escanea el Pipeline Maestro al detectar archivos FLAC, WAV y MP3 nuevos."
                    storage="server"
                    modules={[{ label: "Procesamiento", tab: "analysis" }]}
                    stacked
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-chips-wrap">
                      <FolderOpen size={16} className="settings-section-icon" />
                      <input
                        type="text"
                        className="settings-input settings-input-wide"
                        value={folderInput}
                        onChange={(e) => setFolderInput(e.target.value)}
                        placeholder="Ej: G:\Plex\Musica"
                      />
                      <button
                        type="button"
                        className="settings-btn primary"
                        onClick={() => void handleSaveFolder()}
                        disabled={!isBackendConnected || savingFolder || !folderInput.trim()}
                      >
                        <Save size={13} />
                        <span>{savingFolder ? "Guardando..." : "Guardar ruta"}</span>
                      </button>
                    </div>
                    {recentFolders.length > 0 && (
                      <div className="settings-chips-wrap">
                        {recentFolders.map((folder) => (
                          <span
                            key={folder}
                            className={`settings-preset-chip ${
                              folder === folderInput ? "active" : ""
                            }`}
                          >
                            <button
                              type="button"
                              className="settings-preset-chip-btn"
                              onClick={() => void handleSaveFolder(folder)}
                              title={`Usar ${folder}`}
                            >
                              {folder}
                            </button>
                          </span>
                        ))}
                      </div>
                    )}
                  </OptionRow>
                )}

                {visibility.integRows.lastfm && (
                  <OptionRow
                    title="Last.fm (Scrobbles, Tags y Grafo Colaborativo)"
                    description="Cuenta pública para importar escuchas y API Key para enriquecer géneros, calcular Joyas Olvidadas y construir el grafo de recomendaciones."
                    storage="server"
                    modules={[
                      { label: "Descubrimiento & Last.fm", tab: "discover" },
                      { label: "Procesamiento", tab: "analysis" },
                      { label: "Constelaciones 3D", tab: "visualizer" },
                    ]}
                    stacked
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-kpi-inline">
                      <span
                        className={`settings-status-pill ${
                          lastfmSettings?.has_username ? "ok" : "off"
                        }`}
                      >
                        {lastfmSettings?.username
                          ? `@${lastfmSettings.username}`
                          : "Usuario sin configurar"}
                      </span>
                      <span
                        className={`settings-status-pill ${lastfmSettings?.has_key ? "ok" : "off"}`}
                      >
                        {lastfmSettings?.has_key
                          ? `API Key: ${lastfmSettings.key_masked || "OK"}`
                          : "Sin API Key"}
                      </span>
                      {lastfmSettings?.summary && (
                        <span className="settings-status-pill">
                          {lastfmSettings.summary.matched_scrobbles.toLocaleString("es-ES")} /{" "}
                          {lastfmSettings.summary.total_scrobbles.toLocaleString("es-ES")} scrobbles
                          vinculados
                        </span>
                      )}
                    </div>

                    <div className="settings-subform-grid">
                      <div className="settings-subform-field">
                        <label>Usuario de Last.fm</label>
                        <input
                          type="text"
                          className="settings-input"
                          value={lastfmUserInput}
                          onChange={(e) => setLastfmUserInput(e.target.value)}
                          placeholder="tu_usuario_lastfm"
                        />
                      </div>
                      <div className="settings-subform-field">
                        <label>API Key de Last.fm</label>
                        <input
                          type="password"
                          className="settings-input"
                          value={lastfmKeyInput}
                          onChange={(e) => setLastfmKeyInput(e.target.value)}
                          placeholder={
                            lastfmSettings?.has_key
                              ? "Dejar vacío para conservar actual..."
                              : "Pega tu Last.fm API Key..."
                          }
                        />
                      </div>
                      <div className="settings-subform-field">
                        <label>Alcance manual por defecto (Navegador)</label>
                        <div style={{ display: "flex", gap: "0.4rem", alignItems: "center" }}>
                          <select
                            className="settings-select"
                            style={{ minWidth: 135 }}
                            value={prefs.lastfmHistoryScope}
                            onChange={(e) =>
                              updatePref(
                                "lastfmHistoryScope",
                                e.target.value === "FULL" ? "FULL" : "RECENT"
                              )
                            }
                          >
                            <option value="RECENT">Últimos X meses</option>
                            <option value="FULL">Todo el historial</option>
                          </select>
                          {prefs.lastfmHistoryScope === "RECENT" && (
                            <input
                              type="number"
                              min={1}
                              max={60}
                              className="settings-input"
                              style={{ minWidth: 74, width: 74 }}
                              value={lastfmMonthsDraft}
                              onChange={(e) => {
                                setLastfmMonthsDraft(e.target.value);
                                const n = Number.parseInt(e.target.value, 10);
                                if (Number.isFinite(n) && n >= 1 && n <= 60) {
                                  updatePref("lastfmHistoryMonths", n);
                                }
                              }}
                              onBlur={() => {
                                const n = Number.parseInt(lastfmMonthsDraft, 10);
                                const clamped = Number.isFinite(n)
                                  ? Math.max(1, Math.min(60, n))
                                  : 4;
                                updatePref("lastfmHistoryMonths", clamped);
                                setLastfmMonthsDraft(String(clamped));
                              }}
                              aria-label="Meses recientes de Last.fm"
                            />
                          )}
                        </div>
                      </div>
                    </div>

                    <div className="settings-subform-actions">
                      <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
                        <button
                          type="button"
                          className="settings-btn primary"
                          onClick={() => void handleSaveLastfm()}
                          disabled={!isBackendConnected || savingLastfm}
                        >
                          <Save size={13} />
                          <span>{savingLastfm ? "Guardando..." : "Guardar Last.fm"}</span>
                        </button>
                        {lastfmSettings?.has_key && (
                          <button
                            type="button"
                            className="settings-btn danger-subtle"
                            onClick={() => void handleClearLastfmKey()}
                            disabled={savingLastfm}
                          >
                            <Trash2 size={13} />
                            <span>Borrar API Key</span>
                          </button>
                        )}
                      </div>
                    </div>
                  </OptionRow>
                )}

                {visibility.integRows.traza && (
                  <OptionRow
                    title="Traza (Fuente Canónica de Scrobbles & Features IA)"
                    description="Cuando está configurado, Sonic Anima deja de consultar Last.fm directamente para scrobbles, los consume de forma incremental desde Traza y le envía de vuelta las features acústicas y líricas."
                    storage="server"
                    modules={[
                      { label: "Procesamiento", tab: "analysis" },
                      { label: "Descubrimiento", tab: "discover" },
                    ]}
                    stacked
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-kpi-inline">
                      <span
                        className={`settings-status-pill ${
                          trazaSettings?.is_configured ? "ok" : "off"
                        }`}
                      >
                        <Server size={11} />
                        {trazaSettings?.is_configured
                          ? `Conectado (${trazaSettings.url})`
                          : "Sin configurar"}
                      </span>
                      {trazaSettings?.has_token && (
                        <span className="settings-status-pill ok">
                          Token: {trazaSettings.token_masked || "OK"}
                        </span>
                      )}
                      {trazaSettings?.summary && (
                        <span className="settings-status-pill">
                          {trazaSettings.summary.linked_tracks.toLocaleString("es-ES")}/
                          {trazaSettings.summary.completed_tracks.toLocaleString("es-ES")} pistas
                          vinculadas
                        </span>
                      )}
                    </div>

                    <div className="settings-subform-grid">
                      <div className="settings-subform-field">
                        <label>URL de Traza</label>
                        <input
                          type="text"
                          className="settings-input"
                          value={trazaUrlInput}
                          onChange={(e) => setTrazaUrlInput(e.target.value)}
                          placeholder="http://localhost:4020"
                        />
                      </div>
                      <div className="settings-subform-field">
                        <label>TRAZA_API_TOKEN</label>
                        <input
                          type="password"
                          className="settings-input"
                          value={trazaTokenInput}
                          onChange={(e) => setTrazaTokenInput(e.target.value)}
                          placeholder={
                            trazaSettings?.has_token
                              ? "Dejar vacío para conservar actual..."
                              : "Pega tu token traza_api_..."
                          }
                        />
                      </div>
                    </div>

                    {trazaTestResult && (
                      <div className="settings-inline-msg ok">
                        <CheckCircle2 size={13} style={{ display: "inline", marginRight: 5 }} />
                        {trazaTestResult.message}
                      </div>
                    )}
                    {trazaTestErr && <div className="settings-inline-msg err">{trazaTestErr}</div>}

                    <div className="settings-subform-actions">
                      <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
                        <button
                          type="button"
                          className="settings-btn"
                          onClick={() => void handleTestTraza()}
                          disabled={!isBackendConnected || trazaTesting}
                        >
                          <RefreshCw size={13} className={trazaTesting ? "animate-spin" : ""} />
                          <span>{trazaTesting ? "Probando..." : "Probar conexión"}</span>
                        </button>
                        <button
                          type="button"
                          className="settings-btn primary"
                          onClick={() => void handleSaveTraza()}
                          disabled={!isBackendConnected || trazaSaving}
                        >
                          <Save size={13} />
                          <span>{trazaSaving ? "Guardando..." : "Guardar Traza"}</span>
                        </button>
                        <button
                          type="button"
                          className="settings-btn"
                          onClick={() => void handlePushFeaturesToTraza(true)}
                          disabled={
                            !isBackendConnected ||
                            trazaPushing ||
                            !trazaSettings?.is_configured
                          }
                        >
                          <RefreshCw size={13} className={trazaPushing ? "animate-spin" : ""} />
                          <span>
                            {trazaPushing ? "Enviando..." : "Enviar Features IA a Traza"}
                          </span>
                        </button>
                      </div>
                    </div>
                  </OptionRow>
                )}

                {visibility.integRows.plex && (
                  <OptionRow
                    title="Plex Media Server (Estrellas 0–5★ y Reproducciones)"
                    description="Sincroniza valoraciones por estrellas y view_count de Plex de forma bidireccional vía API HTTP local o lectura directa de com.plexapp.plugins.library.db."
                    storage="server"
                    modules={[
                      { label: "Procesamiento", tab: "analysis" },
                      { label: "Descubrimiento", tab: "discover" },
                      { label: "Lírica & Constelaciones", tab: "lyrics" },
                    ]}
                    stacked
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-kpi-inline">
                      <span
                        className={`settings-status-pill ${
                          plexSettings?.is_configured ? "ok" : "off"
                        }`}
                      >
                        <Server size={11} />
                        {plexSettings?.is_configured
                          ? plexSettings.source_mode === "sqlite"
                            ? "SQLite Configurada"
                            : `API HTTP (${plexSettings.server_url})`
                          : "Sin configurar"}
                      </span>
                      {plexSettings?.has_token && (
                        <span className="settings-status-pill ok">
                          Token: {plexSettings.token_masked || "OK"}
                        </span>
                      )}
                      {plexSettings?.summary && (
                        <span className="settings-status-pill">
                          {plexSettings.summary.matched_plex_items.toLocaleString("es-ES")} pistas
                          vinculadas · {plexSettings.summary.stars_5_count.toLocaleString("es-ES")}{" "}
                          de 5★
                        </span>
                      )}
                    </div>

                    <div className="settings-segmented" role="group" aria-label="Modo de lectura Plex">
                      <button
                        type="button"
                        className={`settings-seg-btn ${plexModeInput === "api" ? "active" : ""}`}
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
                        className={`settings-seg-btn ${
                          plexModeInput === "sqlite" ? "active" : ""
                        }`}
                        onClick={() => {
                          setPlexModeInput("sqlite");
                          setPlexTestResult(null);
                          setPlexTestErr(null);
                        }}
                      >
                        SQLite Read-Only (.db)
                      </button>
                    </div>

                    <div className="settings-subform-grid">
                      {plexModeInput === "api" ? (
                        <>
                          <div className="settings-subform-field">
                            <label>URL del servidor Plex</label>
                            <input
                              type="text"
                              className="settings-input"
                              value={plexUrlInput}
                              onChange={(e) => setPlexUrlInput(e.target.value)}
                              placeholder="http://127.0.0.1:32400"
                            />
                          </div>
                          <div className="settings-subform-field">
                            <label>X-Plex-Token</label>
                            <input
                              type="password"
                              className="settings-input"
                              value={plexTokenInput}
                              onChange={(e) => setPlexTokenInput(e.target.value)}
                              placeholder={
                                plexSettings?.has_token
                                  ? "Dejar vacío para conservar actual..."
                                  : "Pega tu X-Plex-Token..."
                              }
                            />
                          </div>
                        </>
                      ) : (
                        <div className="settings-subform-field">
                          <label>Ruta a com.plexapp.plugins.library.db</label>
                          <input
                            type="text"
                            className="settings-input"
                            value={plexDbInput}
                            onChange={(e) => setPlexDbInput(e.target.value)}
                            placeholder="C:\Users\...\com.plexapp.plugins.library.db"
                          />
                        </div>
                      )}
                    </div>

                    {plexTestResult && (
                      <div className="settings-inline-msg ok">
                        <CheckCircle2 size={13} style={{ display: "inline", marginRight: 5 }} />
                        {plexTestResult.message}
                      </div>
                    )}
                    {plexTestErr && <div className="settings-inline-msg err">{plexTestErr}</div>}

                    <div className="settings-subform-actions">
                      <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
                        <button
                          type="button"
                          className="settings-btn"
                          onClick={() => void handleTestPlex()}
                          disabled={!isBackendConnected || plexTesting}
                        >
                          <RefreshCw size={13} className={plexTesting ? "animate-spin" : ""} />
                          <span>{plexTesting ? "Probando..." : "Probar conexión"}</span>
                        </button>
                        <button
                          type="button"
                          className="settings-btn primary"
                          onClick={() => void handleSavePlex()}
                          disabled={!isBackendConnected || plexSaving}
                        >
                          <Save size={13} />
                          <span>{plexSaving ? "Guardando..." : "Guardar Plex"}</span>
                        </button>
                        {plexSettings?.has_token && (
                          <button
                            type="button"
                            className="settings-btn danger-subtle"
                            onClick={() => void handleClearPlexToken()}
                            disabled={plexSaving}
                          >
                            <Trash2 size={13} />
                            <span>Borrar Token</span>
                          </button>
                        )}
                      </div>
                    </div>
                  </OptionRow>
                )}

                {visibility.integRows.genius && (
                  <OptionRow
                    title="Genius API Client Access Token (Opcional)"
                    description="Facilita la búsqueda asistida de letras desde el editor manual de canciones cuando no existen en archivos locales ni en LRCLIB."
                    storage="server"
                    modules={[{ label: "Lírica & Temas", tab: "lyrics" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <span
                      className={`settings-status-pill ${
                        lyricsSettings?.has_genius_token ? "ok" : ""
                      }`}
                    >
                      {lyricsSettings?.has_genius_token
                        ? lyricsSettings.genius_token_masked || "Configurado"
                        : "Solo búsqueda web"}
                    </span>
                    <input
                      type="password"
                      className="settings-input"
                      value={geniusTokenInput}
                      onChange={(e) => setGeniusTokenInput(e.target.value)}
                      placeholder={
                        lyricsSettings?.has_genius_token
                          ? "Pegar nuevo para reemplazar..."
                          : "Token de genius.com/api-clients"
                      }
                    />
                    <button
                      type="button"
                      className="settings-btn primary"
                      onClick={() => void handleSaveGeniusToken()}
                      disabled={!isBackendConnected || llmSaving || !geniusTokenInput.trim()}
                    >
                      <Save size={13} />
                      <span>Guardar</span>
                    </button>
                    {lyricsSettings?.has_genius_token && (
                      <button
                        type="button"
                        className="settings-btn danger-subtle"
                        onClick={() => void handleClearGeniusToken()}
                        disabled={llmSaving}
                      >
                        <Trash2 size={13} />
                        <span>Limpiar</span>
                      </button>
                    )}
                  </OptionRow>
                )}
              </div>
            </section>
          )}

          {/* SECCIÓN 4: VALORES INICIALES POR MÓDULO */}
          {showSection("module_defaults", visibility.modCount) && (
            <section className="settings-section-card" aria-labelledby="sec-mod-title">
              <div className="settings-section-header">
                <div className="settings-section-title-wrap">
                  <HardDrive size={18} className="settings-section-icon" />
                  <div>
                    <h3 id="sec-mod-title">4. Valores Iniciales por Módulo</h3>
                    <p className="settings-section-desc">
                      Define con qué vista o parámetros arranca cada pestaña al abrirla (los filtros
                      temporales dentro de cada vista siguen siendo interactivos en vivo).
                    </p>
                  </div>
                </div>
                <div className="settings-section-actions">
                  <button
                    type="button"
                    className="settings-btn"
                    onClick={() => {
                      if (
                        !window.confirm(
                          "¿Restaurar los valores iniciales de Descubrimiento, Constelaciones y Procesamiento en este navegador? (No borrará tus credenciales de SQLite)."
                        )
                      ) {
                        return;
                      }
                      resetPrefs("discover");
                      resetPrefs("visualizer");
                      resetPrefs("pipeline");
                      setBanner({
                        kind: "info",
                        text: "Valores iniciales de módulos restaurados en este navegador.",
                      });
                    }}
                  >
                    <RotateCcw size={13} />
                    <span>Restaurar defaults</span>
                  </button>
                </div>
              </div>

              <div className="settings-rows-list">
                {/* Descubrimiento */}
                {visibility.modRows.discoverView && (
                  <OptionRow
                    title="Descubrimiento · Vista inicial"
                    description="Sub-vista seleccionada automáticamente al entrar en Descubrimiento & Last.fm."
                    storage="browser"
                    modules={[{ label: "Descubrimiento & Last.fm", tab: "discover" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <select
                      className="settings-select"
                      value={prefs.discoverDefaultView}
                      onChange={(e) =>
                        updatePref("discoverDefaultView", e.target.value as DiscoverDefaultView)
                      }
                    >
                      <option value="local">En tu librería (Local &amp; Joyas)</option>
                      <option value="external">Fuera de tu librería (Nuevos descubrimientos)</option>
                      <option value="new_releases">Radar de Novedades (Out Now / Soon)</option>
                      <option value="wishlist">Wishlist</option>
                    </select>
                  </OptionRow>
                )}

                {visibility.modRows.discoverWindow && (
                  <OptionRow
                    title="Descubrimiento · Ventana de escuchas semilla por defecto"
                    description="Periodo usado para seleccionar tus artistas y pistas semilla al abrir Descubrimiento."
                    storage="browser"
                    modules={[{ label: "Descubrimiento & Last.fm", tab: "discover" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <select
                      className="settings-select"
                      value={prefs.discoverDefaultSeedWindow}
                      onChange={(e) =>
                        updatePref(
                          "discoverDefaultSeedWindow",
                          e.target.value as RecommendationSeedWindow
                        )
                      }
                    >
                      <option value="30d">Últimos 30 días</option>
                      <option value="90d">Últimos 90 días</option>
                      <option value="180d">Últimos 6 meses (180d)</option>
                      <option value="365d">Último año (365d)</option>
                      <option value="all">Todo el historial</option>
                      <option value="plex_favorites">Favoritas de Plex ★</option>
                    </select>
                  </OptionRow>
                )}

                {visibility.modRows.discoverSocial && (
                  <OptionRow
                    title="Descubrimiento · Balance inicial Acústico vs Grafo Social"
                    description="Peso inicial entre similitud neuronal MERT/CLAP (0%) y proximidad colaborativa en el grafo de Last.fm (100%)."
                    storage="browser"
                    modules={[{ label: "Descubrimiento & Last.fm", tab: "discover" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-range-wrap">
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={prefs.discoverDefaultSocialWeight}
                        onChange={(e) =>
                          updatePref("discoverDefaultSocialWeight", Number(e.target.value))
                        }
                        className="settings-range"
                        aria-label="Balance inicial acústico vs grafo social"
                      />
                      <span className="settings-range-val">
                        {Math.round(prefs.discoverDefaultSocialWeight * 100)}%
                      </span>
                    </div>
                  </OptionRow>
                )}

                {/* Constelaciones 3D */}
                {visibility.modRows.visSpatial && (
                  <OptionRow
                    title="Constelaciones 3D · Proyección espacial inicial"
                    description="Elige si el mapa 3D se abre con la topología UMAP Ultra-Híbrida (recomendado) o con los ejes acústicos manuales."
                    storage="browser"
                    modules={[{ label: "Constelaciones 3D", tab: "visualizer" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-segmented" role="group">
                      <button
                        type="button"
                        className={`settings-seg-btn ${
                          prefs.visualizerSpatialMode === "umap" ? "active" : ""
                        }`}
                        onClick={() => updatePref("visualizerSpatialMode", "umap")}
                      >
                        UMAP Ultra-Híbrido
                      </button>
                      <button
                        type="button"
                        className={`settings-seg-btn ${
                          prefs.visualizerSpatialMode === "manual" ? "active" : ""
                        }`}
                        onClick={() => updatePref("visualizerSpatialMode", "manual")}
                      >
                        Ejes Manuales
                      </button>
                    </div>
                  </OptionRow>
                )}

                {visibility.modRows.visLens && (
                  <OptionRow
                    title="Constelaciones 3D · Lente de color inicial"
                    description="Capa cromática activada al entrar por primera vez en Constelaciones."
                    storage="browser"
                    modules={[{ label: "Constelaciones 3D", tab: "visualizer" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <select
                      className="settings-select"
                      value={prefs.visualizerDefaultColorLens}
                      onChange={(e) =>
                        updatePref(
                          "visualizerDefaultColorLens",
                          e.target.value as VisualizerColorLensDefault
                        )
                      }
                    >
                      <option value="constellations">Constelaciones HDBSCAN</option>
                      <option value="fourth_dimension">4ª Dimensión Acústica</option>
                      <option value="macro_genre">Macro-Género Canónico</option>
                      <option value="lyric_theme">Tema Lírico IA</option>
                      <option value="listening_heatmap">Mapa de Calor de Escuchas</option>
                    </select>
                  </OptionRow>
                )}

                {visibility.modRows.visHdbscan && (
                  <OptionRow
                    title="Constelaciones 3D · Activar clustering HDBSCAN al abrir"
                    description="Muestra automáticamente las etiquetas y centroides de constelaciones calculadas al abrir el mapa 3D."
                    storage="browser"
                    modules={[{ label: "Constelaciones 3D", tab: "visualizer" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <ToggleSwitch
                      checked={prefs.visualizerConstellationsEnabled}
                      onChange={(val) => updatePref("visualizerConstellationsEnabled", val)}
                      labelOn="Activas"
                      labelOff="Apagadas"
                      ariaLabel="Activar clustering HDBSCAN al abrir"
                    />
                  </OptionRow>
                )}

                {visibility.modRows.visHud && (
                  <OptionRow
                    title="Constelaciones 3D · Mostrar HUD flotante de rangos X/Y/Z"
                    description="Muestra u oculta el panel informativo con los límites numéricos de cada eje sobre el lienzo WebGL."
                    storage="browser"
                    modules={[{ label: "Constelaciones 3D", tab: "visualizer" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <ToggleSwitch
                      checked={prefs.showAxisHud}
                      onChange={(val) => updatePref("showAxisHud", val)}
                      labelOn="Visible"
                      labelOff="Oculto"
                      ariaLabel="Mostrar HUD flotante de rangos"
                    />
                  </OptionRow>
                )}

                {visibility.modRows.visAxesPos && (
                  <OptionRow
                    title="Constelaciones 3D · Posición de ejes graduados"
                    description="Ubica los ejes graduados 3D en el marco exterior del cubo o cruzando el origen central (0, 0, 0)."
                    storage="browser"
                    modules={[{ label: "Constelaciones 3D", tab: "visualizer" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-segmented" role="group">
                      <button
                        type="button"
                        className={`settings-seg-btn ${
                          prefs.axesPosition === "border" ? "active" : ""
                        }`}
                        onClick={() => updatePref("axesPosition", "border")}
                      >
                        Marco exterior
                      </button>
                      <button
                        type="button"
                        className={`settings-seg-btn ${
                          prefs.axesPosition === "center" ? "active" : ""
                        }`}
                        onClick={() => updatePref("axesPosition", "center")}
                      >
                        Centro (0,0,0)
                      </button>
                    </div>
                  </OptionRow>
                )}

                {/* Procesamiento / Pipeline Maestro */}
                {visibility.modRows.pipePreset && (
                  <OptionRow
                    title="Procesamiento · Perfil de análisis acústico por defecto"
                    description="DEEP analiza pistas completas en GPU con HPSS, MERT-v1-330M (1024D) y LAION-CLAP (512D). FAST procesa ventanas de 45s solo en CPU."
                    storage="browser"
                    modules={[{ label: "Procesamiento", tab: "analysis" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-segmented" role="group">
                      <button
                        type="button"
                        className={`settings-seg-btn ${
                          prefs.preferredPreset === "DEEP" ? "active" : ""
                        }`}
                        onClick={() => updatePref("preferredPreset", "DEEP" as PresetType)}
                      >
                        DEEP (GPU Lossless)
                      </button>
                      <button
                        type="button"
                        className={`settings-seg-btn ${
                          prefs.preferredPreset === "FAST" ? "active" : ""
                        }`}
                        onClick={() => updatePref("preferredPreset", "FAST" as PresetType)}
                      >
                        FAST (CPU 45s)
                      </button>
                    </div>
                  </OptionRow>
                )}

                {visibility.modRows.pipePolicy && (
                  <OptionRow
                    title="Procesamiento · Política de re-análisis"
                    description="Indica si el Pipeline Maestro actualiza pistas antiguas de menor calidad al perfil elegido o solo procesa archivos nuevos pendientes."
                    storage="browser"
                    modules={[{ label: "Procesamiento", tab: "analysis" }]}
                    onNavigateToTab={onNavigateToTab}
                  >
                    <select
                      className="settings-select"
                      value={prefs.preferredPolicy}
                      onChange={(e) =>
                        updatePref("preferredPolicy", e.target.value as ReanalysisPolicy)
                      }
                    >
                      <option value="UPGRADE_QUALITY">Mejorar calidad a perfil elegido</option>
                      <option value="UNANALYZED_ONLY">Solo pistas nuevas / pendientes</option>
                    </select>
                  </OptionRow>
                )}

                {visibility.modRows.pipeStages && (
                  <OptionRow
                    title="Procesamiento · Fases incluidas por defecto en el Pipeline 1-Clic"
                    description="Marca qué etapas aparecen preseleccionadas al entrar en Procesamiento (sincronizadas en tiempo real con el panel del Pipeline)."
                    storage="browser"
                    modules={[{ label: "Procesamiento", tab: "analysis" }]}
                    stacked
                    onNavigateToTab={onNavigateToTab}
                  >
                    <div className="settings-stage-grid">
                      <div className="settings-stage-item">
                        <div className="settings-stage-item-text">
                          <strong>Enriquecimiento MusicBrainz / Last.fm</strong>
                          <span>Tags comunitarios y metadatos</span>
                        </div>
                        <ToggleSwitch
                          checked={prefs.includeEnrichment}
                          onChange={(v) => updatePref("includeEnrichment", v)}
                          labelOn="Sí"
                          labelOff="No"
                          ariaLabel="Incluir enriquecimiento por defecto"
                        />
                      </div>

                      <div className="settings-stage-item">
                        <div className="settings-stage-item-text">
                          <strong>Sincronización Last.fm</strong>
                          <span>Scrobbles recientes incrementales</span>
                        </div>
                        <ToggleSwitch
                          checked={prefs.includeLastfmSync}
                          onChange={(v) => updatePref("includeLastfmSync", v)}
                          labelOn="Sí"
                          labelOff="No"
                          ariaLabel="Incluir Last.fm por defecto"
                        />
                      </div>

                      <div className="settings-stage-item">
                        <div className="settings-stage-item-text">
                          <strong>Sincronización Plex</strong>
                          <span>Importar estrellas 0–5★</span>
                        </div>
                        <ToggleSwitch
                          checked={prefs.includePlexSync}
                          onChange={(v) => updatePref("includePlexSync", v)}
                          labelOn="Sí"
                          labelOff="No"
                          ariaLabel="Incluir Plex por defecto"
                        />
                      </div>

                      <div className="settings-stage-item">
                        <div className="settings-stage-item-text">
                          <strong>Proyecciones 3D UMAP</strong>
                          <span>Pre-cálculo espacial para el mapa</span>
                        </div>
                        <ToggleSwitch
                          checked={prefs.includeProjections}
                          onChange={(v) => updatePref("includeProjections", v)}
                          labelOn="Sí"
                          labelOff="No"
                          ariaLabel="Incluir proyecciones por defecto"
                        />
                      </div>

                      <div className="settings-stage-item">
                        <div className="settings-stage-item-text">
                          <strong>Barrido completo Constelaciones</strong>
                          <span>Todos los tamaños HDBSCAN en caché</span>
                        </div>
                        <ToggleSwitch
                          checked={prefs.fullConstellationSweep}
                          onChange={(v) => updatePref("fullConstellationSweep", v)}
                          labelOn="Sí"
                          labelOff="No"
                          ariaLabel="Incluir barrido completo por defecto"
                        />
                      </div>

                      <div className="settings-stage-item">
                        <div className="settings-stage-item-text">
                          <strong>Captura de Letras + RAG</strong>
                          <span>Local / LRCLIB e índice FTS5 + E5</span>
                        </div>
                        <ToggleSwitch
                          checked={prefs.includeLyricsRag}
                          onChange={(v) => updatePref("includeLyricsRag", v)}
                          labelOn="Sí"
                          labelOff="No"
                          ariaLabel="Incluir captura de letras por defecto"
                        />
                      </div>

                      <div className="settings-stage-item">
                        <div className="settings-stage-item-text">
                          <strong>Análisis Temático LLM</strong>
                          <span>Sub-temas de canciones y álbumes</span>
                        </div>
                        <ToggleSwitch
                          checked={prefs.includeLyricsLlm}
                          onChange={(v) => updatePref("includeLyricsLlm", v)}
                          labelOn="Sí"
                          labelOff="No"
                          ariaLabel="Incluir análisis temático LLM por defecto"
                        />
                      </div>
                    </div>
                  </OptionRow>
                )}
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
};

export default SettingsTab;
