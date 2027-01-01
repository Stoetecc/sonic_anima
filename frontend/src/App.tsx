import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BookOpen,
  Compass,
  FlaskConical,
  Keyboard,
  Loader2,
  Orbit,
  RefreshCw,
  Search,
  Settings,
  X,
} from "lucide-react";
import { apiClient } from "./api/client";
import { LyricsTab } from "./components/LyricsTab/LyricsTab";
import { CommandPaletteModal } from "./components/common/CommandPaletteModal";
import { ErrorBoundary } from "./components/common/ErrorBoundary";
import { GlobalPlayerBar } from "./components/common/GlobalPlayerBar";
import { KeyboardShortcutsModal } from "./components/common/KeyboardShortcutsModal";
import { SystemMetricsBar } from "./components/common/SystemMetricsBar";
import { ChatProvider, useChatContext } from "./context/ChatContext";
import { PlayerProvider, usePlayerState } from "./context/PlayerContext";
import { SettingsSectionId } from "./types";
import { getUiPreferences } from "./utils/uiPreferences";
import type { VisualizerFocusRequest } from "./components/VisualizerTab/VisualizerTab";

const DiscoverTab = React.lazy(() =>
  import("./components/DiscoverTab/DiscoverTab").then((m) => ({ default: m.DiscoverTab }))
);
const VisualizerTab = React.lazy(() =>
  import("./components/VisualizerTab/VisualizerTab").then((m) => ({ default: m.VisualizerTab }))
);
const ExperimentsTab = React.lazy(() =>
  import("./components/ExperimentsTab/ExperimentsTab").then((m) => ({ default: m.ExperimentsTab }))
);
const AnalysisTab = React.lazy(() =>
  import("./components/AnalysisTab/AnalysisTab").then((m) => ({ default: m.AnalysisTab }))
);
const SettingsTab = React.lazy(() =>
  import("./components/SettingsTab/SettingsTab").then((m) => ({ default: m.SettingsTab }))
);

const TabSuspenseFallback: React.FC = () => (
  <div
    className="tab-suspense-fallback"
    role="status"
    aria-live="polite"
    style={{
      display: "flex",
      flexDirection: "column",
      alignItems: "center",
      justifyContent: "center",
      gap: "0.75rem",
      minHeight: "52vh",
      color: "rgba(226, 232, 240, 0.78)",
      fontSize: "0.9rem",
    }}
  >
    <Loader2 size={26} className="animate-spin" style={{ color: "#38bdf8" }} />
    <span>Cargando módulo...</span>
  </div>
);

type ActiveTab = "lyrics" | "discover" | "visualizer" | "experiments" | "analysis" | "settings";
const STORAGE_KEY_ACTIVE_TAB = "sonic_anima_active_tab";
const STORAGE_KEY_ACTIVE_EXPERIMENT = "sonic_anima_active_experiment";

const AppShell: React.FC = () => {
  const { queue } = usePlayerState();
  const { chatLoading, hasUnreadChatResponse, setIsLyricsTabVisible } = useChatContext();
  const [activeTab, setActiveTabState] = useState<ActiveTab>(() => {
    try {
      const startupPolicy = getUiPreferences().startupTabPolicy;
      if (startupPolicy !== "last") {
        return startupPolicy;
      }
      const saved = localStorage.getItem(STORAGE_KEY_ACTIVE_TAB);
      if (saved === "audiolab") {
        localStorage.setItem(STORAGE_KEY_ACTIVE_TAB, "experiments");
        localStorage.setItem(STORAGE_KEY_ACTIVE_EXPERIMENT, "audio_lab");
        return "experiments";
      }
      if (
        saved &&
        ["lyrics", "discover", "visualizer", "experiments", "analysis", "settings"].includes(saved)
      ) {
        return saved as ActiveTab;
      }
    } catch {
      // ignore
    }
    return "lyrics";
  });

  const [settingsJump, setSettingsJump] = useState<{
    section: SettingsSectionId;
    nonce: number;
  }>({ section: "all", nonce: 0 });

  const [externalChatPrompt, setExternalChatPrompt] = useState<{
    prompt: string;
    nonce: number;
  } | null>(null);
  const [visualizerFocusRequest, setVisualizerFocusRequest] =
    useState<VisualizerFocusRequest | null>(null);
  const [commandPaletteOpen, setCommandPaletteOpen] = useState<boolean>(false);
  const [shortcutsOpen, setShortcutsOpen] = useState<boolean>(false);

  const [isBackendConnected, setIsBackendConnected] = useState<boolean>(true);
  const [isBackendBusy, setIsBackendBusy] = useState<boolean>(false);
  const [showOfflineToast, setShowOfflineToast] = useState<boolean>(false);
  const [showBusyToast, setShowBusyToast] = useState<boolean>(false);
  const [isCheckingHealth, setIsCheckingHealth] = useState<boolean>(false);

  const checkConnection = useCallback(async () => {
    try {
      await apiClient.checkHealth(6000);
      setIsBackendConnected(true);
      setIsBackendBusy(false);
      return true;
    } catch {
      setIsBackendConnected(false);
      return false;
    }
  }, []);

  const handleManualRetry = async () => {
    setIsCheckingHealth(true);
    try {
      const ok = await checkConnection();
      if (!ok) {
        setShowOfflineToast(true);
      }
    } finally {
      setIsCheckingHealth(false);
    }
  };

  // Monitor continuo del servicio de fondo con prevención de solapamiento y tolerancia a fluctuaciones
  useEffect(() => {
    let consecutiveErrors = 0;
    let isChecking = false;
    let isCancelled = false;
    let timeoutId: ReturnType<typeof setTimeout> | undefined;

    const ping = async () => {
      // Si la pestaña está en segundo plano (minimizada u oculta), no saturar la red ni provocar falsos timeouts
      if (typeof document !== "undefined" && document.hidden) {
        timeoutId = setTimeout(ping, 10000);
        return;
      }

      if (isChecking) {
        timeoutId = setTimeout(ping, 4000);
        return;
      }

      isChecking = true;
      try {
        await apiClient.checkHealth(6000);
        if (!isCancelled) {
          consecutiveErrors = 0;
          setIsBackendConnected(true);
          setIsBackendBusy(false);
        }
      } catch {
        if (!isCancelled) {
          consecutiveErrors++;
          // Si hay 1 a 3 demoras consecutivas (>6s cada una), el backend está en cálculo intensivo
          if (consecutiveErrors < 4) {
            setIsBackendBusy(true);
            setIsBackendConnected(true);
          } else {
            // Solo tras 4 fallos consecutivos sin respuesta (~25s) declarar pérdida de conexión
            setIsBackendBusy(false);
            setIsBackendConnected(false);
          }
        }
      } finally {
        isChecking = false;
        if (!isCancelled) {
          const nextInterval = consecutiveErrors > 0 ? 4000 : 8000;
          timeoutId = setTimeout(ping, nextInterval);
        }
      }
    };

    timeoutId = setTimeout(ping, 3000);

    const onVisibilityChange = () => {
      if (!document.hidden && consecutiveErrors > 0) {
        // Al regresar a la pestaña activa, comprobar inmediatamente si había fallos pendientes
        clearTimeout(timeoutId);
        ping();
      }
    };
    document.addEventListener("visibilitychange", onVisibilityChange);

    return () => {
      isCancelled = true;
      clearTimeout(timeoutId);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, []);

  // Popup de Servidor Desconectado (Offline): sale desde arriba y se esconde a los 8s
  useEffect(() => {
    let hideTimer: ReturnType<typeof setTimeout> | undefined;
    if (!isBackendConnected) {
      setShowOfflineToast(true);
      hideTimer = setTimeout(() => {
        setShowOfflineToast(false);
      }, 8000);
    } else {
      setShowOfflineToast(false);
    }
    return () => {
      if (hideTimer) clearTimeout(hideTimer);
    };
  }, [isBackendConnected]);

  // Popup de Cálculo intensivo en CPU/GPU: sale desde arriba y se esconde a los 6s
  useEffect(() => {
    let hideTimer: ReturnType<typeof setTimeout> | undefined;
    if (isBackendBusy && isBackendConnected) {
      setShowBusyToast(true);
      hideTimer = setTimeout(() => {
        setShowBusyToast(false);
      }, 6000);
    } else {
      setShowBusyToast(false);
    }
    return () => {
      if (hideTimer) clearTimeout(hideTimer);
    };
  }, [isBackendBusy, isBackendConnected]);

  const setActiveTab = useCallback((tab: ActiveTab) => {
    setActiveTabState(tab);
    try {
      localStorage.setItem(STORAGE_KEY_ACTIVE_TAB, tab);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    setIsLyricsTabVisible(activeTab === "lyrics");
  }, [activeTab, setIsLyricsTabVisible]);

  const focusTracksInVisualizer = useCallback(
    (trackIds: number[], primaryTrackId?: number) => {
      if (!trackIds.length) return;
      setVisualizerFocusRequest({
        trackIds,
        primaryTrackId: primaryTrackId ?? trackIds[0],
        nonce: Date.now(),
      });
      setActiveTab("visualizer");
    },
    [setActiveTab]
  );

  // Atajos globales de teclado: Ctrl+K (paleta), ? (atajos), 1-6 (pestañas), R (reset cámara 3D)
  useEffect(() => {
    const TAB_ORDER: ActiveTab[] = [
      "lyrics",
      "discover",
      "visualizer",
      "experiments",
      "analysis",
      "settings",
    ];
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setShortcutsOpen(false);
        setCommandPaletteOpen((prev) => !prev);
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (commandPaletteOpen) return;
      if (shortcutsOpen) {
        if (e.key === "?") {
          e.preventDefault();
          setShortcutsOpen(false);
        }
        return;
      }

      const target = e.target;
      if (target instanceof HTMLElement) {
        const tag = target.tagName;
        if (
          tag === "INPUT" ||
          tag === "TEXTAREA" ||
          tag === "SELECT" ||
          target.isContentEditable ||
          target.closest('[contenteditable="true"]')
        ) {
          return;
        }
      }

      if (e.key === "?") {
        e.preventDefault();
        setShortcutsOpen(true);
      } else if (e.key >= "1" && e.key <= "6") {
        const nextTab = TAB_ORDER[Number(e.key) - 1];
        if (nextTab) setActiveTab(nextTab);
      } else if (e.key.toLowerCase() === "r" && activeTab === "visualizer") {
        window.dispatchEvent(new CustomEvent("sonic-visualizer-reset-camera"));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeTab, commandPaletteOpen, shortcutsOpen, setActiveTab]);

  const openSettings = useCallback(
    (section: SettingsSectionId = "all") => {
      setSettingsJump({ section, nonce: Date.now() });
      setActiveTab("settings");
    },
    [setActiveTab]
  );

  return (
    <div className={`app-shell${queue.length > 0 ? " has-global-player" : ""}`}>
      {/* Contenedor flotante de notificaciones superiores (Overlay fijo: NO desplaza la UI) */}
      <div className="global-toast-container" aria-live="polite">
        {/* Popup Desconexión: Servidor Web FastAPI sin respuesta */}
        {showOfflineToast && (
          <aside
            className="global-popup-toast toast-offline"
            role="alert"
          >
            <div className="toast-main">
              <AlertTriangle size={20} className="toast-icon" />
              <div className="toast-text">
                <span className="toast-title">Servidor Web FastAPI sin respuesta</span>
                <span className="toast-sub">
                  {window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
                    ? `No se recibe respuesta de ${window.location.host}. Para reiniciar el servicio, ejecuta start_app.bat o haz clic en el icono de la bandeja del sistema.`
                    : `No se recibe respuesta del servidor remoto (${window.location.host}). Comprueba que Sonic Anima esté encendido y accesible en la red.`}
                </span>
              </div>
            </div>
            <div className="toast-actions">
              <button
                type="button"
                className="btn-toast-retry"
                onClick={handleManualRetry}
                disabled={isCheckingHealth}
              >
                <RefreshCw size={13} className={isCheckingHealth ? "animate-spin" : ""} />
                <span>{isCheckingHealth ? "Comprobando..." : "Reintentar conexión"}</span>
              </button>
              <button
                type="button"
                className="toast-close-btn"
                onClick={() => setShowOfflineToast(false)}
                title="Cerrar aviso"
                aria-label="Cerrar aviso de desconexión"
              >
                <X size={14} />
              </button>
            </div>
          </aside>
        )}

        {/* Popup Cálculo intensivo: CPU/GPU procesando */}
        {showBusyToast && (
          <aside
            className="global-popup-toast toast-busy"
            role="status"
          >
            <div className="toast-main">
              <Loader2 size={18} className="animate-spin text-amber-400 toast-icon" />
              <div className="toast-text">
                <span className="toast-title">Cálculo intensivo en CPU/GPU</span>
                <span className="toast-sub">
                  El backend está procesando proyecciones o constelaciones pesadas. La telemetría en vivo se actualizará en unos segundos.
                </span>
              </div>
            </div>
            <div className="toast-actions">
              <button
                type="button"
                className="toast-close-btn"
                onClick={() => setShowBusyToast(false)}
                title="Cerrar aviso"
                aria-label="Cerrar aviso de cálculo intensivo"
              >
                <X size={14} />
              </button>
            </div>
          </aside>
        )}
      </div>

      <header className="app-header">
        <div className="brand-block">
          <div className="brand-logo">
            <img
              src="/favicon.svg"
              alt="Sonic Anima"
              width={38}
              height={38}
              style={{ borderRadius: 10, display: "block" }}
            />
          </div>
          <div>
            <h1>Sonic Anima</h1>
            <span className="brand-sub">
              Curaduría Musical IA · RAG Lírico &amp; Acústico · Descubrimiento &amp; Constelaciones
            </span>
          </div>
          {!isBackendConnected && (
            <button
              type="button"
              className="header-offline-pill"
              onClick={() => setShowOfflineToast(true)}
              title="El servidor no responde. Haz clic para reintentar la conexión."
            >
              <AlertTriangle size={13} />
              <span>Servidor sin respuesta (reintentar)</span>
            </button>
          )}
        </div>

        <div className="app-header-nav-wrap">
          <nav className="app-tabs" aria-label="Secciones principales">
            <button
              type="button"
              className={activeTab === "lyrics" ? "tab-btn active" : "tab-btn"}
              aria-current={activeTab === "lyrics" ? "page" : undefined}
              onClick={() => setActiveTab("lyrics")}
            >
              <BookOpen size={16} />
              <span>Lírica, Temas &amp; Chatbot IA</span>
              {chatLoading && activeTab !== "lyrics" ? (
                <Loader2 size={12} className="animate-spin" style={{ color: "#38bdf8", marginLeft: "0.2rem" }} />
              ) : hasUnreadChatResponse && activeTab !== "lyrics" ? (
                <span className="tab-unread-dot" title="Nueva respuesta del Chatbot IA" />
              ) : null}
            </button>

            <button
              type="button"
              className={activeTab === "discover" ? "tab-btn active" : "tab-btn"}
              aria-current={activeTab === "discover" ? "page" : undefined}
              onClick={() => setActiveTab("discover")}
            >
              <Compass size={16} />
              <span>Descubrimiento &amp; Last.fm</span>
            </button>

            <button
              type="button"
              className={activeTab === "visualizer" ? "tab-btn active" : "tab-btn"}
              aria-current={activeTab === "visualizer" ? "page" : undefined}
              onClick={() => setActiveTab("visualizer")}
            >
              <Orbit size={16} />
              <span>Constelaciones</span>
            </button>

            <button
              type="button"
              className={activeTab === "experiments" ? "tab-btn active" : "tab-btn"}
              aria-current={activeTab === "experiments" ? "page" : undefined}
              onClick={() => setActiveTab("experiments")}
            >
              <FlaskConical size={16} />
              <span>Experimentos</span>
            </button>
          </nav>

          <div className="app-system-actions" aria-label="Herramientas de sistema">
            <SystemMetricsBar isBackendConnected={isBackendConnected} />
            <button
              type="button"
              className="sys-tab-btn cp-header-trigger"
              onClick={() => setCommandPaletteOpen(true)}
              title="Paleta de comandos y búsqueda global (Ctrl+K)"
              aria-label="Abrir paleta de comandos"
            >
              <Search size={14} />
              <span>Buscar</span>
              <span className="cp-kbd">Ctrl+K</span>
            </button>
            <button
              type="button"
              className="sys-tab-btn"
              onClick={() => setShortcutsOpen(true)}
              title="Atajos de teclado (?)"
              aria-label="Ver atajos de teclado"
            >
              <Keyboard size={14} />
            </button>
            <button
              type="button"
              className={activeTab === "analysis" ? "sys-tab-btn active" : "sys-tab-btn"}
              aria-current={activeTab === "analysis" ? "page" : undefined}
              onClick={() => setActiveTab("analysis")}
              title="Procesamiento de Biblioteca y Sincronización"
            >
              <Activity size={14} />
              <span>Procesamiento</span>
            </button>
            <button
              type="button"
              className={activeTab === "settings" ? "sys-tab-btn active" : "sys-tab-btn"}
              aria-current={activeTab === "settings" ? "page" : undefined}
              onClick={() => openSettings("all")}
              title="Opciones y Configuración Central de todos los módulos"
            >
              <Settings size={14} />
              <span>Opciones</span>
            </button>
          </div>
        </div>
      </header>

      <main className="app-main">
        <ErrorBoundary resetKey={activeTab} title="Error cargando esta sección de Sonic Anima">
          {activeTab === "lyrics" && (
            <LyricsTab
              externalChatPrompt={externalChatPrompt}
              onNavigateToSettings={openSettings}
            />
          )}
          <React.Suspense fallback={<TabSuspenseFallback />}>
            {activeTab === "discover" && (
              <DiscoverTab
                onNavigateToProcessing={() => setActiveTab("analysis")}
                onNavigateToSettings={openSettings}
              />
            )}
            {activeTab === "visualizer" && (
              <ErrorBoundary
                resetKey="visualizer-webgl"
                title="Error en el motor WebGL 3D de Constelaciones"
              >
                <VisualizerTab
                  onNavigateToProcessing={() => setActiveTab("analysis")}
                  focusRequest={visualizerFocusRequest}
                  onAskChatbotAboutTrack={(prompt) => {
                    setExternalChatPrompt({ prompt, nonce: Date.now() });
                    setActiveTab("lyrics");
                  }}
                />
              </ErrorBoundary>
            )}
            {activeTab === "experiments" && (
              <ExperimentsTab onFocusTracksInVisualizer={focusTracksInVisualizer} />
            )}
            {activeTab === "analysis" && (
              <AnalysisTab
                onNavigateToLyrics={() => setActiveTab("lyrics")}
                onNavigateToSettings={openSettings}
                isBackendConnected={isBackendConnected}
                onRetryConnection={handleManualRetry}
              />
            )}
            {activeTab === "settings" && (
              <SettingsTab
                initialSection={settingsJump.section}
                sectionNonce={settingsJump.nonce}
                isBackendConnected={isBackendConnected}
                onNavigateToTab={(tab) => setActiveTab(tab)}
              />
            )}
          </React.Suspense>
        </ErrorBoundary>
      </main>
      <GlobalPlayerBar />
      <CommandPaletteModal
        open={commandPaletteOpen}
        onClose={() => setCommandPaletteOpen(false)}
        onNavigateTab={setActiveTab}
        onOpenSettings={openSettings}
        onAskChatbot={(prompt) => {
          setExternalChatPrompt({ prompt, nonce: Date.now() });
          setActiveTab("lyrics");
        }}
        onFocusTracksInVisualizer={focusTracksInVisualizer}
        onOpenShortcuts={() => setShortcutsOpen(true)}
      />
      <KeyboardShortcutsModal
        open={shortcutsOpen}
        onClose={() => setShortcutsOpen(false)}
      />
    </div>
  );
};

export const App: React.FC = () => (
  <PlayerProvider>
    <ChatProvider>
      <AppShell />
    </ChatProvider>
  </PlayerProvider>
);

export default App;
