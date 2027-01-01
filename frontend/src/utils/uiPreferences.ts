import { useCallback, useEffect, useState } from "react";
import {
  DiscoverDefaultView,
  PresetType,
  ReanalysisPolicy,
  RecommendationSeedWindow,
  StartupTabPolicy,
  SystemMetricsIntervalSec,
  SystemMetricsMemUnit,
  SystemMetricsPctMode,
  VisualizerColorLensDefault,
} from "../types";

export interface UiPreferences {
  // Interfaz, Audio y Telemetría Global
  sysMetricsVisible: boolean;
  sysMetricsIntervalSec: SystemMetricsIntervalSec;
  sysMetricsMemUnit: SystemMetricsMemUnit;
  sysMetricsPctMode: SystemMetricsPctMode;
  sysMetricsShowGpuTemp: boolean;
  startupTabPolicy: StartupTabPolicy;
  playerVolume: number;

  // Descubrimiento & Last.fm
  discoverDefaultView: DiscoverDefaultView;
  discoverDefaultSeedWindow: RecommendationSeedWindow;
  discoverDefaultSocialWeight: number;
  lastfmHistoryScope: "RECENT" | "FULL";
  lastfmHistoryMonths: number;

  // Constelaciones 3D
  visualizerSpatialMode: "umap" | "manual";
  visualizerDefaultColorLens: VisualizerColorLensDefault;
  visualizerConstellationsEnabled: boolean;
  showAxisHud: boolean;
  axesPosition: "border" | "center";

  // Procesamiento / Pipeline Maestro
  lastFolderPath: string;
  preferredPreset: PresetType;
  preferredPolicy: ReanalysisPolicy;
  includeEnrichment: boolean;
  includeLastfmSync: boolean;
  includePlexSync: boolean;
  includeProjections: boolean;
  fullConstellationSweep: boolean;
  includeLyricsRag: boolean;
  includeLyricsLlm: boolean;
}

export const UI_PREF_STORAGE_KEYS: Record<keyof UiPreferences, string> = {
  sysMetricsVisible: "sonic_anima_sys_metrics_visible",
  sysMetricsIntervalSec: "sonic_anima_sys_metrics_interval_sec",
  sysMetricsMemUnit: "sonic_anima_sys_metrics_mem_unit",
  sysMetricsPctMode: "sonic_anima_sys_metrics_pct_mode",
  sysMetricsShowGpuTemp: "sonic_anima_sys_metrics_show_temp",
  startupTabPolicy: "sonic_anima_startup_tab_policy",
  playerVolume: "sonic_anima_player_volume",

  discoverDefaultView: "sonic_anima_discover_default_view",
  discoverDefaultSeedWindow: "sonic_anima_discover_seed_window",
  discoverDefaultSocialWeight: "sonic_anima_discover_social_weight",
  lastfmHistoryScope: "sonic_anima_lastfm_history_scope",
  lastfmHistoryMonths: "sonic_anima_lastfm_history_months",

  visualizerSpatialMode: "sonic_anima_spatial_mode",
  visualizerDefaultColorLens: "sonic_anima_default_color_lens",
  visualizerConstellationsEnabled: "sonic_anima_default_constellations_on",
  showAxisHud: "sonic_anima_show_axis_hud",
  axesPosition: "sonic_anima_axes_position",

  lastFolderPath: "sonic_anima_last_folder_path",
  preferredPreset: "sonic_anima_preferred_preset",
  preferredPolicy: "sonic_anima_preferred_policy",
  includeEnrichment: "sonic_anima_include_enrichment",
  includeLastfmSync: "sonic_anima_include_lastfm_sync",
  includePlexSync: "sonic_anima_include_plex_sync",
  includeProjections: "sonic_anima_include_projections",
  fullConstellationSweep: "sonic_anima_full_constellation_sweep",
  includeLyricsRag: "sonic_anima_include_lyrics_rag",
  includeLyricsLlm: "sonic_anima_include_lyrics_llm",
};

export const DEFAULT_UI_PREFERENCES: UiPreferences = {
  sysMetricsVisible: true,
  sysMetricsIntervalSec: 3,
  sysMetricsMemUnit: "gb",
  sysMetricsPctMode: "used",
  sysMetricsShowGpuTemp: false,
  startupTabPolicy: "last",
  playerVolume: 0.85,

  discoverDefaultView: "local",
  discoverDefaultSeedWindow: "180d",
  discoverDefaultSocialWeight: 0.6,
  lastfmHistoryScope: "RECENT",
  lastfmHistoryMonths: 4,

  visualizerSpatialMode: "umap",
  visualizerDefaultColorLens: "constellations",
  visualizerConstellationsEnabled: true,
  showAxisHud: false,
  axesPosition: "border",

  lastFolderPath: "",
  preferredPreset: "DEEP",
  preferredPolicy: "UPGRADE_QUALITY",
  includeEnrichment: true,
  includeLastfmSync: true,
  includePlexSync: true,
  includeProjections: true,
  fullConstellationSweep: true,
  includeLyricsRag: false,
  includeLyricsLlm: true,
};

const PREFS_EVENT_NAME = "sonic_anima_ui_prefs_changed";

const VALID_SEED_WINDOWS: readonly RecommendationSeedWindow[] = [
  "30d",
  "90d",
  "180d",
  "365d",
  "all",
  "plex_favorites",
];

const VALID_STARTUP_TABS: readonly StartupTabPolicy[] = [
  "last",
  "lyrics",
  "discover",
  "visualizer",
  "analysis",
];

const VALID_DISCOVER_VIEWS: readonly DiscoverDefaultView[] = [
  "local",
  "external",
  "new_releases",
  "wishlist",
];

const VALID_COLOR_LENSES: readonly VisualizerColorLensDefault[] = [
  "constellations",
  "fourth_dimension",
  "macro_genre",
  "lyric_theme",
  "listening_heatmap",
];

function safeGet(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeSet(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // ignore storage quota/privacy issues
  }
}

function readBool(key: string, fallback: boolean): boolean {
  const raw = safeGet(key);
  if (raw === "true") return true;
  if (raw === "false") return false;
  return fallback;
}

function readNumber(key: string, fallback: number, min: number, max: number): number {
  const raw = safeGet(key);
  if (raw === null) return fallback;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(max, Math.max(min, parsed));
}

export function getUiPreferences(): UiPreferences {
  const rawInterval = Number(safeGet(UI_PREF_STORAGE_KEYS.sysMetricsIntervalSec));
  const sysMetricsIntervalSec: SystemMetricsIntervalSec =
    rawInterval === 1 || rawInterval === 3 || rawInterval === 5
      ? rawInterval
      : DEFAULT_UI_PREFERENCES.sysMetricsIntervalSec;

  const rawMemUnit = safeGet(UI_PREF_STORAGE_KEYS.sysMetricsMemUnit);
  const sysMetricsMemUnit: SystemMetricsMemUnit =
    rawMemUnit === "pct" ? "pct" : rawMemUnit === "gb" ? "gb" : DEFAULT_UI_PREFERENCES.sysMetricsMemUnit;

  const rawPctMode = safeGet(UI_PREF_STORAGE_KEYS.sysMetricsPctMode);
  const sysMetricsPctMode: SystemMetricsPctMode =
    rawPctMode === "free" ? "free" : rawPctMode === "used" ? "used" : DEFAULT_UI_PREFERENCES.sysMetricsPctMode;

  const rawStartup = safeGet(UI_PREF_STORAGE_KEYS.startupTabPolicy) as StartupTabPolicy | null;
  const startupTabPolicy: StartupTabPolicy =
    rawStartup && VALID_STARTUP_TABS.includes(rawStartup)
      ? rawStartup
      : DEFAULT_UI_PREFERENCES.startupTabPolicy;

  const rawDiscoverView = safeGet(UI_PREF_STORAGE_KEYS.discoverDefaultView) as DiscoverDefaultView | null;
  const discoverDefaultView: DiscoverDefaultView =
    rawDiscoverView && VALID_DISCOVER_VIEWS.includes(rawDiscoverView)
      ? rawDiscoverView
      : DEFAULT_UI_PREFERENCES.discoverDefaultView;

  const rawSeedWindow = safeGet(UI_PREF_STORAGE_KEYS.discoverDefaultSeedWindow) as RecommendationSeedWindow | null;
  const discoverDefaultSeedWindow: RecommendationSeedWindow =
    rawSeedWindow && VALID_SEED_WINDOWS.includes(rawSeedWindow)
      ? rawSeedWindow
      : DEFAULT_UI_PREFERENCES.discoverDefaultSeedWindow;

  const rawScope = safeGet(UI_PREF_STORAGE_KEYS.lastfmHistoryScope);
  const lastfmHistoryScope: "RECENT" | "FULL" = rawScope === "FULL" ? "FULL" : "RECENT";

  const rawSpatial = safeGet(UI_PREF_STORAGE_KEYS.visualizerSpatialMode);
  const visualizerSpatialMode: "umap" | "manual" = rawSpatial === "manual" ? "manual" : "umap";

  const rawLens = safeGet(UI_PREF_STORAGE_KEYS.visualizerDefaultColorLens) as VisualizerColorLensDefault | null;
  const visualizerDefaultColorLens: VisualizerColorLensDefault =
    rawLens && VALID_COLOR_LENSES.includes(rawLens)
      ? rawLens
      : DEFAULT_UI_PREFERENCES.visualizerDefaultColorLens;

  const rawAxesPos = safeGet(UI_PREF_STORAGE_KEYS.axesPosition);
  const axesPosition: "border" | "center" = rawAxesPos === "center" ? "center" : "border";

  const rawPreset = safeGet(UI_PREF_STORAGE_KEYS.preferredPreset);
  const preferredPreset: PresetType = rawPreset === "FAST" ? "FAST" : "DEEP";

  const rawPolicy = safeGet(UI_PREF_STORAGE_KEYS.preferredPolicy);
  const preferredPolicy: ReanalysisPolicy =
    rawPolicy === "UNANALYZED_ONLY" ? "UNANALYZED_ONLY" : "UPGRADE_QUALITY";

  return {
    sysMetricsVisible: readBool(UI_PREF_STORAGE_KEYS.sysMetricsVisible, DEFAULT_UI_PREFERENCES.sysMetricsVisible),
    sysMetricsIntervalSec,
    sysMetricsMemUnit,
    sysMetricsPctMode,
    sysMetricsShowGpuTemp: readBool(
      UI_PREF_STORAGE_KEYS.sysMetricsShowGpuTemp,
      DEFAULT_UI_PREFERENCES.sysMetricsShowGpuTemp
    ),
    startupTabPolicy,
    playerVolume: readNumber(
      UI_PREF_STORAGE_KEYS.playerVolume,
      DEFAULT_UI_PREFERENCES.playerVolume,
      0,
      1
    ),

    discoverDefaultView,
    discoverDefaultSeedWindow,
    discoverDefaultSocialWeight: readNumber(
      UI_PREF_STORAGE_KEYS.discoverDefaultSocialWeight,
      DEFAULT_UI_PREFERENCES.discoverDefaultSocialWeight,
      0,
      1
    ),
    lastfmHistoryScope,
    lastfmHistoryMonths: Math.round(
      readNumber(
        UI_PREF_STORAGE_KEYS.lastfmHistoryMonths,
        DEFAULT_UI_PREFERENCES.lastfmHistoryMonths,
        1,
        60
      )
    ),

    visualizerSpatialMode,
    visualizerDefaultColorLens,
    visualizerConstellationsEnabled: readBool(
      UI_PREF_STORAGE_KEYS.visualizerConstellationsEnabled,
      DEFAULT_UI_PREFERENCES.visualizerConstellationsEnabled
    ),
    showAxisHud: readBool(UI_PREF_STORAGE_KEYS.showAxisHud, DEFAULT_UI_PREFERENCES.showAxisHud),
    axesPosition,

    lastFolderPath: safeGet(UI_PREF_STORAGE_KEYS.lastFolderPath) ?? DEFAULT_UI_PREFERENCES.lastFolderPath,
    preferredPreset,
    preferredPolicy,
    includeEnrichment: readBool(UI_PREF_STORAGE_KEYS.includeEnrichment, DEFAULT_UI_PREFERENCES.includeEnrichment),
    includeLastfmSync: readBool(UI_PREF_STORAGE_KEYS.includeLastfmSync, DEFAULT_UI_PREFERENCES.includeLastfmSync),
    includePlexSync: readBool(UI_PREF_STORAGE_KEYS.includePlexSync, DEFAULT_UI_PREFERENCES.includePlexSync),
    includeProjections: readBool(UI_PREF_STORAGE_KEYS.includeProjections, DEFAULT_UI_PREFERENCES.includeProjections),
    fullConstellationSweep: readBool(
      UI_PREF_STORAGE_KEYS.fullConstellationSweep,
      DEFAULT_UI_PREFERENCES.fullConstellationSweep
    ),
    includeLyricsRag: readBool(UI_PREF_STORAGE_KEYS.includeLyricsRag, DEFAULT_UI_PREFERENCES.includeLyricsRag),
    includeLyricsLlm: readBool(UI_PREF_STORAGE_KEYS.includeLyricsLlm, DEFAULT_UI_PREFERENCES.includeLyricsLlm),
  };
}

function emitPrefsChanged(): void {
  try {
    window.dispatchEvent(new CustomEvent(PREFS_EVENT_NAME));
  } catch {
    // ignore
  }
}

export function updateUiPreference<K extends keyof UiPreferences>(
  key: K,
  value: UiPreferences[K]
): UiPreferences {
  const storageKey = UI_PREF_STORAGE_KEYS[key];
  let normalized = value;
  if (key === "lastfmHistoryMonths" && typeof value === "number") {
    normalized = Math.max(1, Math.min(60, Math.round(value))) as UiPreferences[K];
  } else if ((key === "playerVolume" || key === "discoverDefaultSocialWeight") && typeof value === "number") {
    normalized = Math.max(0, Math.min(1, value)) as UiPreferences[K];
  }
  safeSet(storageKey, String(normalized));
  emitPrefsChanged();
  return getUiPreferences();
}

const SCOPE_KEYS: Record<"interface" | "discover" | "visualizer" | "pipeline", Array<keyof UiPreferences>> = {
  interface: [
    "sysMetricsVisible",
    "sysMetricsIntervalSec",
    "sysMetricsMemUnit",
    "sysMetricsPctMode",
    "sysMetricsShowGpuTemp",
    "startupTabPolicy",
    "playerVolume",
  ],
  discover: [
    "discoverDefaultView",
    "discoverDefaultSeedWindow",
    "discoverDefaultSocialWeight",
    "lastfmHistoryScope",
    "lastfmHistoryMonths",
  ],
  visualizer: [
    "visualizerSpatialMode",
    "visualizerDefaultColorLens",
    "visualizerConstellationsEnabled",
    "showAxisHud",
    "axesPosition",
  ],
  pipeline: [
    "preferredPreset",
    "preferredPolicy",
    "includeEnrichment",
    "includeLastfmSync",
    "includePlexSync",
    "includeProjections",
    "fullConstellationSweep",
    "includeLyricsRag",
    "includeLyricsLlm",
  ],
};

export function resetUiPreferences(
  scope: "all" | "interface" | "discover" | "visualizer" | "pipeline" = "all"
): UiPreferences {
  const keysToReset: Array<keyof UiPreferences> =
    scope === "all"
      ? [
          ...SCOPE_KEYS.interface,
          ...SCOPE_KEYS.discover,
          ...SCOPE_KEYS.visualizer,
          ...SCOPE_KEYS.pipeline,
        ]
      : SCOPE_KEYS[scope];

  for (const key of keysToReset) {
    safeSet(UI_PREF_STORAGE_KEYS[key], String(DEFAULT_UI_PREFERENCES[key]));
  }
  emitPrefsChanged();
  return getUiPreferences();
}

export function useUiPreferences(): [
  UiPreferences,
  <K extends keyof UiPreferences>(key: K, value: UiPreferences[K]) => UiPreferences,
  (scope?: "all" | "interface" | "discover" | "visualizer" | "pipeline") => UiPreferences,
] {
  const [prefs, setPrefs] = useState<UiPreferences>(() => getUiPreferences());

  useEffect(() => {
    const sync = () => {
      setPrefs(getUiPreferences());
    };
    window.addEventListener(PREFS_EVENT_NAME, sync);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener(PREFS_EVENT_NAME, sync);
      window.removeEventListener("storage", sync);
    };
  }, []);

  const update = useCallback(
    <K extends keyof UiPreferences>(key: K, value: UiPreferences[K]): UiPreferences => {
      const next = updateUiPreference(key, value);
      setPrefs(next);
      return next;
    },
    []
  );

  const reset = useCallback(
    (scope: "all" | "interface" | "discover" | "visualizer" | "pipeline" = "all"): UiPreferences => {
      const next = resetUiPreferences(scope);
      setPrefs(next);
      return next;
    },
    []
  );

  return [prefs, update, reset];
}
