import { ScalingType } from "../types";

export interface ScaledSeriesResult {
  normalized01: Float32Array;
  minVal: number;
  maxVal: number;
  p05Val: number;
  medianVal: number;
  p95Val: number;
}

/**
 * Calcula valores normalizados [0.0, 1.0] para la coloración dinámica o los ejes manuales
 * aplicando el escalado matemático seleccionado:
 * - 'linear': Escalado Min-Max clásico.
 * - 'robust': Escalado por Rango Intercuartílico / Percentiles 5% - 95% (inmune a outliers como canciones de 22 min).
 * - 'logarithmic': Transformación log1p seguida de Min-Max.
 */
export function scaleMetricArray(values: number[], mode: ScalingType): ScaledSeriesResult {
  const n = values.length;
  const out = new Float32Array(n);
  if (n === 0) {
    return { normalized01: out, minVal: 0, maxVal: 1, p05Val: 0, medianVal: 0.5, p95Val: 1 };
  }

  const clean = new Float64Array(n);
  let minRaw = Infinity;
  let maxRaw = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = Number.isFinite(values[i]) ? values[i] : 0;
    clean[i] = v;
    if (v < minRaw) minRaw = v;
    if (v > maxRaw) maxRaw = v;
  }

  const sorted = Float64Array.from(clean).sort();
  const p05Val = sorted[Math.floor((n - 1) * 0.05)];
  const medianVal = sorted[Math.floor((n - 1) * 0.5)];
  const p95Val = sorted[Math.floor((n - 1) * 0.95)];

  if (mode === "logarithmic") {
    const maxLog = Math.log1p(Math.max(0, maxRaw - minRaw));
    const denom = maxLog > 1e-9 ? maxLog : 1.0;
    for (let i = 0; i < n; i++) {
      out[i] = Math.log1p(Math.max(0, clean[i] - minRaw)) / denom;
    }
  } else if (mode === "robust") {
    const span = p95Val - p05Val > 1e-9 ? p95Val - p05Val : maxRaw - minRaw || 1.0;
    const low = p95Val - p05Val > 1e-9 ? p05Val : minRaw;
    for (let i = 0; i < n; i++) {
      const t = (clean[i] - low) / span;
      out[i] = Math.max(0, Math.min(1, t));
    }
  } else {
    const span = maxRaw - minRaw > 1e-9 ? maxRaw - minRaw : 1.0;
    for (let i = 0; i < n; i++) {
      out[i] = Math.max(0, Math.min(1, (clean[i] - minRaw) / span));
    }
  }

  return {
    normalized01: out,
    minVal: minRaw,
    maxVal: maxRaw,
    p05Val,
    medianVal,
    p95Val,
  };
}

export const METRIC_LABELS: Record<string, string> = {
  year: "Año de Lanzamiento (Época)",
  bpm: "BPM / Tempo (Beat This! IA)",
  beat_stability: "Estabilidad del Pulso (0-1)",
  beats_per_bar: "Pulsos por Compás (Time Signature)",
  meter_complexity: "Complejidad Métrica (Prog / Tool)",
  duration_sec: "Duración (seg)",
  rms_energy_mean: "Energía RMS (Media)",
  rms_energy_std: "Energía RMS (Desv. Est. / Dinámica)",
  rms_energy_p90_p10_spread: "Dispersión de Energía RMS (P90-P10)",
  rms_energy_median: "Energía RMS (Mediana)",
  rms_energy_p10: "Energía RMS (Percentil 10)",
  rms_energy_p90: "Energía RMS (Percentil 90)",
  dynamic_range_db: "Rango Dinámico (dB P90-P10)",
  crest_factor_db: "Crest Factor / Factor de Cresta (dB)",
  lufs_integrated_approx: "Sonoridad Integrada (LUFS aprox.)",
  zero_crossing_rate_mean: "Tasa de Cruces por Cero (ZCR)",
  zero_crossing_rate_std: "Tasa de Cruces por Cero (Desv. Est.)",
  zero_crossing_rate_median: "Tasa de Cruces por Cero (Mediana)",
  zero_crossing_rate_p10: "Tasa de Cruces por Cero (P10)",
  zero_crossing_rate_p90: "Tasa de Cruces por Cero (P90)",
  spectral_centroid_mean: "Brillo / Centroide Espectral (Hz)",
  spectral_centroid_std: "Centroide Espectral (Desv. Est.)",
  spectral_centroid_median: "Centroide Espectral (Mediana)",
  spectral_centroid_p10: "Centroide Espectral (Percentil 10)",
  spectral_centroid_p90: "Centroide Espectral (Percentil 90)",
  spectral_rolloff_mean: "Rolloff Espectral 85% (Hz)",
  spectral_rolloff_std: "Rolloff Espectral (Desv. Est.)",
  spectral_rolloff_median: "Rolloff Espectral (Mediana)",
  spectral_rolloff_p10: "Rolloff Espectral (Percentil 10)",
  spectral_rolloff_p90: "Rolloff Espectral (Percentil 90)",
  spectral_bandwidth_mean: "Ancho de Banda Espectral (Hz)",
  spectral_bandwidth_std: "Ancho de Banda Espectral (Desv. Est.)",
  spectral_bandwidth_median: "Ancho de Banda Espectral (Mediana)",
  spectral_bandwidth_p10: "Ancho de Banda Espectral (Percentil 10)",
  spectral_bandwidth_p90: "Ancho de Banda Espectral (Percentil 90)",
  spectral_flatness_mean: "Planitud Espectral / Ruido",
  spectral_flatness_std: "Planitud Espectral (Desv. Est.)",
  spectral_flatness_median: "Planitud Espectral (Mediana)",
  spectral_flatness_p10: "Planitud Espectral (Percentil 10)",
  spectral_flatness_p90: "Planitud Espectral (Percentil 90)",
  onset_strength_mean: "Fuerza de Transitorios (Onsets)",
  onset_strength_std: "Fuerza de Transitorios (Desv. Est.)",
  onset_strength_median: "Fuerza de Transitorios (Mediana)",
  onset_strength_p10: "Fuerza de Transitorios (Percentil 10)",
  onset_strength_p90: "Fuerza de Transitorios (Percentil 90)",
  key_pitch_class: "Tonalidad Estimada (Pitch Class)",
  tonal_strength: "Claridad Tonal (Chroma)",
  harmonic_ratio: "Ratio Armónico (HPSS)",
  percussive_ratio: "Ratio Percusivo (HPSS)",
  onset_density_per_sec: "Densidad de Golpes (Onsets/s)",
  ultrasonic_energy_ratio: "Energía Ultrasónica (>16 kHz)",
  clap_temporal_variation: "Evolución Semántica (LAION-CLAP)",
  vocal_score: "Presencia Vocal (Vocal vs Instrumental)",
  camelot_number: "Rueda de Camelot (1-12h)",
  tonal_mode: "Modo Tonal (1: Mayor / 0: Menor)",
  key_correlation: "Definición Tonal (Correlación K-S)",
  lyric_valence: "Valencia Lírica (-1 Trágico a +1 Eufórico)",
  poetic_density: "Densidad Poética (Riqueza Léxica IA)",
  user_play_count: "Reproducciones Last.fm (Scrobbles)",
  user_rating: "Valoración Plex (0–5★)",
};

export const DESCRIPTOR_LABELS: Record<string, string> = {
  rms_energy: "Energía RMS",
  zero_crossing_rate: "Cruces por Cero (ZCR)",
  spectral_centroid: "Centroide Espectral (Brillo)",
  spectral_rolloff: "Rolloff Espectral (85%)",
  spectral_bandwidth: "Ancho de Banda Espectral",
  spectral_flatness: "Planitud Espectral (Ruido)",
  onset_strength: "Fuerza de Transitorios (Onsets)",
};

export const STAT_SUFFIXES = [
  "mean",
  "median",
  "std",
  "p10",
  "p90",
  "p90_p10_spread",
] as const;

export type StatType = (typeof STAT_SUFFIXES)[number];

export const STAT_LABELS: Record<string, string> = {
  mean: "Media",
  median: "Mediana",
  std: "Desv. Est.",
  p10: "Percentil 10",
  p90: "Percentil 90",
  p90_p10_spread: "Dispersión P90-P10",
};

export const BASE_METRIC_LABELS: Record<string, string> = {
  year: "Año de Lanzamiento",
  bpm: "BPM / Tempo",
  beat_stability: "Estabilidad del Pulso",
  beats_per_bar: "Pulsos por Compás",
  meter_complexity: "Complejidad Métrica",
  duration_sec: "Duración (seg)",
  rms_energy: "Energía RMS",
  dynamic_range_db: "Rango Dinámico (dB)",
  crest_factor_db: "Factor de Cresta (dB)",
  lufs_integrated_approx: "Sonoridad Integrada (LUFS)",
  zero_crossing_rate: "Tasa de Cruces por Cero (ZCR)",
  spectral_centroid: "Brillo / Centroide Espectral",
  spectral_rolloff: "Rolloff Espectral (85%)",
  spectral_bandwidth: "Ancho de Banda Espectral",
  spectral_flatness: "Planitud Espectral (Ruido)",
  onset_strength: "Fuerza de Transitorios (Onsets)",
  tonal_strength: "Claridad Tonal (Chroma)",
  key_pitch_class: "Tonalidad Estimada",
  harmonic_ratio: "Ratio Armónico (HPSS)",
  percussive_ratio: "Ratio Percusivo (HPSS)",
  onset_density_per_sec: "Densidad de Golpes (Onsets/s)",
  ultrasonic_energy_ratio: "Energía Ultrasónica (>16 kHz)",
  clap_temporal_variation: "Evolución Semántica (CLAP)",
  vocal_score: "Presencia Vocal",
  camelot_number: "Rueda de Camelot",
  tonal_mode: "Modo Tonal",
  key_correlation: "Definición Tonal",
  lyric_valence: "Valencia Lírica (-1 Trágico a +1 Eufórico)",
  poetic_density: "Densidad Poética (Riqueza Léxica IA)",
  user_play_count: "Reproducciones Last.fm (Scrobbles)",
  user_rating: "Valoración Plex (0–5★)",
};

export interface MetricCategory {
  label: string;
  keys: string[];
}

/**
 * Métricas excluidas de los selectores de ejes manuales y colorimetría por ser
 * redundantes (ej. percussive_ratio vs harmonic_ratio, rolloff vs centroide, rms/crest vs lufs/rango dinámico),
 * artefactos de compresión técnica (ultrasonic_energy_ratio en MP3 vs FLAC),
 * obsoletas para música polifónica (zero_crossing_rate) o nominales/circulares (key_pitch_class).
 */
export const EXCLUDED_AXIS_METRICS = new Set<string>([
  "ultrasonic_energy_ratio",
  "zero_crossing_rate",
  "key_pitch_class",
  "percussive_ratio",
  "spectral_rolloff",
  "spectral_bandwidth",
  "rms_energy",
  "crest_factor_db",
]);

export const METRIC_CATEGORIES: MetricCategory[] = [
  {
    label: "📅 Época y Metadatos",
    keys: ["year", "duration_sec"],
  },
  {
    label: "🎙️ Voz y Presencia",
    keys: ["vocal_score"],
  },
  {
    label: "🎵 Ritmo y Compás",
    keys: ["bpm", "beat_stability", "beats_per_bar", "meter_complexity"],
  },
  {
    label: "🔊 Dinámica y Sonoridad",
    keys: ["lufs_integrated_approx", "dynamic_range_db"],
  },
  {
    label: "🌈 Timbre y Espectro",
    keys: [
      "spectral_centroid",
      "spectral_flatness",
      "onset_strength",
    ],
  },
  {
    label: "🎼 Tonalidad y Armonía",
    keys: [
      "camelot_number",
      "tonal_mode",
      "key_correlation",
      "tonal_strength",
      "harmonic_ratio",
      "onset_density_per_sec",
      "clap_temporal_variation",
    ],
  },
  {
    label: "📜 Lírica y Semántica IA",
    keys: ["lyric_valence", "poetic_density"],
  },
  {
    label: "⭐ Telemetría & Valoraciones",
    keys: ["user_rating", "user_play_count"],
  },
];

export interface ManualAxesPreset {
  id: string;
  letter: string;
  name: string;
  x: string;
  y: string;
  z: string;
  xLabel: string;
  yLabel: string;
  zLabel: string;
  description: string;
}

export const MANUAL_AXES_PRESETS: ManualAxesPreset[] = [
  {
    id: "groove_pulse",
    letter: "A",
    name: "Groove & Pulso",
    x: "bpm",
    y: "beat_stability",
    z: "harmonic_ratio",
    xLabel: "BPM",
    yLabel: "Estabilidad del Pulso",
    zLabel: "Ratio Armónico",
    description: "Separa ritmos robóticos de bateristas con swing y cuantifica la pegada rítmica.",
  },
  {
    id: "progressive_meter",
    letter: "B",
    name: "Progresivo & Métrica",
    x: "meter_complexity",
    y: "beats_per_bar",
    z: "clap_temporal_variation",
    xLabel: "Complejidad Métrica",
    yLabel: "Pulsos por Compás",
    zLabel: "Evolución CLAP",
    description: "Aísla bandas complejas (Tool, King Crimson) con compases impares y polirritmias.",
  },
  {
    id: "timeline_history",
    letter: "C",
    name: "Línea Temporal & Historia",
    x: "year",
    y: "bpm",
    z: "lufs_integrated_approx",
    xLabel: "Año de Lanzamiento",
    yLabel: "BPM",
    zLabel: "Sonoridad LUFS",
    description: "Mapea la evolución de la música a través de las décadas frente a la Guerra del Volumen.",
  },
  {
    id: "loudness_war",
    letter: "D",
    name: "Mastering & Loudness War",
    x: "lufs_integrated_approx",
    y: "dynamic_range_db",
    z: "spectral_centroid_mean",
    xLabel: "Sonoridad LUFS",
    yLabel: "Rango Dinámico dB",
    zLabel: "Centroide (Brillo)",
    description: "Detecta masters aplastados por limitadores frente a grabaciones audiófilas con aire.",
  },
  {
    id: "timbre_texture",
    letter: "E",
    name: "Timbre & Textura",
    x: "spectral_centroid_mean",
    y: "spectral_flatness_mean",
    z: "onset_density_per_sec",
    xLabel: "Centroide Espectral",
    yLabel: "Planitud Espectral",
    zLabel: "Densidad de Golpes",
    description: "Contrasta timbres oscuros/brillantes con texturas armónicas o ruidosas hiperactivas.",
  },
  {
    id: "classical_structure",
    letter: "F",
    name: "Estructura Clásica",
    x: "duration_sec",
    y: "tonal_strength",
    z: "dynamic_range_db",
    xLabel: "Duración (seg)",
    yLabel: "Claridad Tonal",
    zLabel: "Rango Dinámico dB",
    description: "Identifica suites orquestales y progresivas con amplio desarrollo y contrastes sonoros.",
  },
  {
    id: "lyrical_dissonance",
    letter: "G",
    name: "Disonancia Lírico-Acústica",
    x: "bpm",
    y: "lyric_valence",
    z: "rms_energy_mean",
    xLabel: "Tempo (BPM)",
    yLabel: "Valencia Lírica (-1..+1)",
    zLabel: "Energía Acústica (RMS)",
    description: "Detecta contrastes entre música rápida/enérgica y letras melancólicas o introspectivas.",
  },
  {
    id: "lastfm_habits",
    letter: "H",
    name: "Hábitos de Escucha Last.fm",
    x: "year",
    y: "user_play_count",
    z: "bpm",
    xLabel: "Año de Lanzamiento",
    yLabel: "Reproducciones (Scrobbles)",
    zLabel: "Tempo (BPM)",
    description: "Contrasta tus canciones más reproducidas con la época y el tempo para detectar favoritos y joyas olvidadas.",
  },
];

export function resolvePresetAxisKey(
  targetKey: string,
  availableMetrics: string[]
): string {
  if (!availableMetrics || availableMetrics.length === 0) return targetKey;
  if (availableMetrics.includes(targetKey)) return targetKey;

  const { baseKey, statKey } = decomposeMetricKey(targetKey);
  return composeMetricKey(baseKey, statKey, availableMetrics);
}

export function getActivePresetId(
  axisX: string,
  axisY: string,
  axisZ: string | undefined,
  dimensions: 2 | 3
): string | null {
  const bx = decomposeMetricKey(axisX).baseKey;
  const by = decomposeMetricKey(axisY).baseKey;
  const bz = axisZ ? decomposeMetricKey(axisZ).baseKey : null;

  for (const preset of MANUAL_AXES_PRESETS) {
    const px = decomposeMetricKey(preset.x).baseKey;
    const py = decomposeMetricKey(preset.y).baseKey;
    const pz = decomposeMetricKey(preset.z).baseKey;

    if (dimensions === 3) {
      if (bx === px && by === py && bz === pz) {
        return preset.id;
      }
    } else {
      if (bx === px && by === py) {
        return preset.id;
      }
    }
  }
  return null;
}

export function decomposeMetricKey(fullKey: string): { baseKey: string; statKey: string | null } {
  for (const suffix of STAT_SUFFIXES) {
    if (fullKey.endsWith(`_${suffix}`)) {
      return {
        baseKey: fullKey.slice(0, -(suffix.length + 1)),
        statKey: suffix,
      };
    }
  }
  return { baseKey: fullKey, statKey: null };
}

export function composeMetricKey(
  baseKey: string,
  statKey: string | null,
  availableMetrics: string[]
): string {
  if (statKey) {
    const candidate = `${baseKey}_${statKey}`;
    if (availableMetrics.includes(candidate)) {
      return candidate;
    }
  }
  if (availableMetrics.includes(baseKey)) {
    return baseKey;
  }
  if (availableMetrics.includes(`${baseKey}_mean`)) {
    return `${baseKey}_mean`;
  }
  const matching = availableMetrics.find((m) => m.startsWith(`${baseKey}_`));
  if (matching) return matching;

  return availableMetrics[0] || baseKey;
}

export interface BaseMetricInfo {
  baseKey: string;
  label: string;
  availableStats: { id: string; label: string }[];
  defaultFullKey: string;
}

export function analyzeAvailableMetrics(availableMetrics: string[]): Map<string, BaseMetricInfo> {
  const map = new Map<string, BaseMetricInfo>();

  for (const m of availableMetrics) {
    const { baseKey, statKey } = decomposeMetricKey(m);
    if (EXCLUDED_AXIS_METRICS.has(baseKey)) {
      continue;
    }
    let info = map.get(baseKey);
    if (!info) {
      info = {
        baseKey,
        label: BASE_METRIC_LABELS[baseKey] || getMetricLabel(baseKey),
        availableStats: [],
        defaultFullKey: m,
      };
      map.set(baseKey, info);
    }
    if (statKey) {
      if (!info.availableStats.some((s) => s.id === statKey)) {
        info.availableStats.push({
          id: statKey,
          label: STAT_LABELS[statKey] || statKey,
        });
      }
      if (statKey === "mean") {
        info.defaultFullKey = m;
      }
    } else {
      info.defaultFullKey = m;
    }
  }

  const orderMap = new Map<string, number>(STAT_SUFFIXES.map((s, idx) => [s, idx]));
  for (const info of map.values()) {
    info.availableStats.sort((a, b) => {
      const idxA = orderMap.get(a.id) ?? 99;
      const idxB = orderMap.get(b.id) ?? 99;
      return idxA - idxB;
    });
  }

  return map;
}

/**
 * Devuelve una descripción legible por humanos para cualquier métrica de audio.
 * Si no está en el diccionario estático, la formatea inteligentemente eliminando
 * notaciones de programación como snake_case y sufijos técnicos.
 */
export function getMetricLabel(key: string): string {
  if (METRIC_LABELS[key]) {
    return METRIC_LABELS[key];
  }

  // Coeficientes Cepstrales MFCC (ej. mfcc_01_mean)
  const mfccMatch = key.match(/^mfcc_(\d+)(?:_(mean|std|median|p10|p90))?$/i);
  if (mfccMatch) {
    const num = parseInt(mfccMatch[1], 10);
    const suffix = mfccMatch[2];
    const suffixMap: Record<string, string> = {
      mean: " (Media)",
      std: " (Desv. Est.)",
      median: " (Mediana)",
      p10: " (Percentil 10)",
      p90: " (Percentil 90)",
    };
    return `MFCC Coeficiente ${num}${suffix ? suffixMap[suffix] || "" : ""}`;
  }

  let label = key;
  let suffixText = "";
  const statSuffixes: [RegExp, string][] = [
    [/_p90_p10_spread$/, " (Dispersión P90-P10)"],
    [/_mean$/, " (Media)"],
    [/_std$/, " (Desv. Est.)"],
    [/_median$/, " (Mediana)"],
    [/_p10$/, " (Percentil 10)"],
    [/_p90$/, " (Percentil 90)"],
  ];

  for (const [regex, text] of statSuffixes) {
    if (regex.test(label)) {
      suffixText = text;
      label = label.replace(regex, "");
      break;
    }
  }

  const knownPrefixes: Record<string, string> = {
    rms_energy: "Energía RMS",
    zero_crossing_rate: "Tasa de Cruces por Cero (ZCR)",
    spectral_centroid: "Centroide Espectral",
    spectral_rolloff: "Rolloff Espectral",
    spectral_bandwidth: "Ancho de Banda Espectral",
    spectral_flatness: "Planitud Espectral",
    onset_strength: "Fuerza de Transitorios",
    duration_sec: "Duración (seg)",
    dynamic_range_db: "Rango Dinámico (dB)",
    crest_factor_db: "Factor de Cresta (dB)",
    lufs_integrated_approx: "Sonoridad Integrada (LUFS)",
    ultrasonic_energy_ratio: "Energía Ultrasónica (>16 kHz)",
    tonal_strength: "Claridad Tonal",
    harmonic_ratio: "Ratio Armónico",
    percussive_ratio: "Ratio Percusivo",
    bpm: "BPM / Tempo",
  };

  if (knownPrefixes[label]) {
    return `${knownPrefixes[label]}${suffixText}`;
  }

  // Fallback genérico legible: "my_custom_metric" -> "My Custom Metric"
  const words = label.split("_").map((w) => w.charAt(0).toUpperCase() + w.slice(1));
  return `${words.join(" ")}${suffixText}`;
}

/**
 * Resumen ultracorto para tooltips o pills en la barra de control de ejes manuales
 */
export function getMetricQuickHint(key: string): string {
  const hints: Record<string, string> = {
    year: "Año de lanzamiento del tema",
    bpm: "Tempo / velocidad rítmica",
    duration_sec: "Duración en segundos",
    rms_energy_mean: "Potencia media (RMS)",
    rms_energy_std: "Variación dinámica de volumen",
    rms_energy_p90_p10_spread: "Dispersión P90-P10 de energía",
    dynamic_range_db: "Rango dinámico (dB P90-P10)",
    crest_factor_db: "Factor de cresta / transitorios",
    lufs_integrated_approx: "Sonoridad percibida (LUFS)",
    spectral_centroid_mean: "Brillo frecuencial (Hz)",
    spectral_centroid_std: "Dispersión de brillo (Hz)",
    spectral_rolloff_mean: "Límite agudos 85% (Hz)",
    zero_crossing_rate_mean: "Cruces por cero (ZCR / ruido)",
    spectral_bandwidth_mean: "Ancho de banda espectral",
    spectral_flatness_mean: "Planitud (ruido vs tono puro)",
    harmonic_ratio: "Componente armónico / melódico",
    percussive_ratio: "Componente percusivo / rítmico",
    onset_strength_mean: "Fuerza de ataque de notas",
    onset_density_per_sec: "Densidad de golpes (onsets/s)",
    tonal_strength: "Claridad armónica (Chroma)",
    ultrasonic_energy_ratio: "Energía ultrasónica (>16 kHz)",
    clap_temporal_variation: "Evolución semántica CLAP",
    vocal_score: "Nivel de voz / canto humano frente a música instrumental (0-1)",
    camelot_number: "Posición armónica en la rueda Camelot (1 a 12 horas)",
    tonal_mode: "Modo armónico: Mayor (1.0) vs Menor (0.0)",
    key_correlation: "Claridad y definición de la tonalidad K-S (0-1)",
    user_play_count: "Conteo total de reproducciones (scrobbles) en Last.fm",
    user_rating: "Valoración por estrellas importada de Plex (0.0 a 5.0★)",
  };
  return hints[key] || getMetricLabel(key);
}

/**
 * Formatea un valor numérico de métrica con su unidad musical/acústica correspondiente
 * (BPM, kHz, Hz, dB, LUFS, %, s, etc.)
 */
export function formatMetricValue(value: number, key: string, short: boolean = false): string {
  if (!Number.isFinite(value)) return "N/A";
  const cleanKey = key.toLowerCase();

  // Año de lanzamiento
  if (cleanKey === "year") {
    return value > 0 ? `${Math.round(value)}` : "Desconocido";
  }

  // Reproducciones Last.fm
  if (cleanKey === "user_play_count") {
    return `${Math.round(value).toLocaleString("es-ES")} escuchas`;
  }

  // Valoración por estrellas Plex (TASK-039)
  if (cleanKey === "user_rating") {
    return value > 0 ? `${value.toFixed(1)} ★` : "Sin puntuar";
  }

  // Presencia Vocal (TASK-009)
  if (cleanKey.includes("vocal_score")) {
    return `${(value * 100).toFixed(0)}% vocal`;
  }

  // Rueda de Camelot (ROADMAP-006)
  if (cleanKey.includes("camelot_number")) {
    return `${Math.round(value)}h (Camelot)`;
  }

  // Modo Tonal
  if (cleanKey.includes("tonal_mode")) {
    return value >= 0.5 ? "Mayor" : "Menor";
  }

  // Definición tonal / correlación
  if (cleanKey.includes("key_correlation")) {
    return value.toFixed(2);
  }

  // BPM / Tempo
  if (cleanKey.includes("bpm")) {
    return `${value.toFixed(1)} ${short ? "bpm" : "BPM"}`;
  }

  // Duración en minutos:segundos o segundos
  if (cleanKey.includes("duration_sec") || cleanKey === "duration") {
    if (value >= 60) {
      const mins = Math.floor(value / 60);
      const secs = Math.floor(value % 60);
      return `${mins}:${secs.toString().padStart(2, "0")}${short ? "" : " min"}`;
    }
    return `${value.toFixed(1)}s`;
  }

  // Frecuencias espectrales (Hz / kHz)
  if (
    cleanKey.includes("spectral_centroid") ||
    cleanKey.includes("spectral_rolloff") ||
    cleanKey.includes("spectral_bandwidth")
  ) {
    if (Math.abs(value) >= 1000) {
      return `${(value / 1000).toFixed(1)} kHz`;
    }
    return `${Math.round(value)} Hz`;
  }

  // Decibelios y Sonoridad integrada
  if (cleanKey.includes("dynamic_range_db") || cleanKey.includes("crest_factor_db")) {
    return `${value.toFixed(1)} dB`;
  }
  if (cleanKey.includes("lufs")) {
    return `${value.toFixed(1)} LUFS`;
  }

  // Ratios / Porcentajes normalizados [0.0 - 1.0]
  if (
    cleanKey.includes("harmonic_ratio") ||
    cleanKey.includes("percussive_ratio") ||
    cleanKey.includes("spectral_flatness") ||
    cleanKey.includes("ultrasonic_energy_ratio")
  ) {
    return `${(value * 100).toFixed(1)}%`;
  }

  // Cruces por cero y energía RMS
  if (cleanKey.includes("zero_crossing_rate") || cleanKey.includes("rms_energy")) {
    return value.toFixed(3);
  }

  // Densidad de onsets por segundo
  if (cleanKey.includes("onset_density")) {
    return `${value.toFixed(1)}/s`;
  }

  // Claridad tonal
  if (cleanKey.includes("tonal_strength")) {
    return value.toFixed(2);
  }

  // Fallback con separadores de miles y 2 decimales
  if (Math.abs(value) >= 1000) {
    return value.toLocaleString("es-ES", { maximumFractionDigits: 1 });
  }
  return value.toLocaleString("es-ES", { maximumFractionDigits: 2 });
}

export function getMetricShortTitle(key: string): string {
  const shortMap: Record<string, string> = {
    bpm: "BPM",
    duration_sec: "Duración",
    rms_energy_mean: "Energía RMS",
    rms_energy_std: "Dinámica RMS",
    dynamic_range_db: "Rango Dinámico",
    crest_factor_db: "Crest Factor",
    lufs_integrated_approx: "LUFS",
    spectral_centroid_mean: "Brillo (Centroide)",
    spectral_rolloff_mean: "Rolloff 85%",
    spectral_bandwidth_mean: "Ancho de Banda",
    spectral_flatness_mean: "Planitud",
    zero_crossing_rate_mean: "ZCR (Cruces)",
    harmonic_ratio: "Armónicos",
    percussive_ratio: "Percusión",
    onset_strength_mean: "Ataque Onsets",
    tonal_strength: "Claridad Tonal",
    vocal_score: "Voz",
    camelot_number: "Rueda Camelot",
    tonal_mode: "Modo",
    key_correlation: "Def. Tonal",
  };
  return shortMap[key] || getMetricLabel(key).split("(")[0].trim();
}

export interface AxisRangeInfo {
  axisId: "x" | "y" | "z" | "4";
  axisKey: string;
  name: string;
  shortLabel: string;
  minVal: number;
  centerVal: number;
  maxVal: number;
  minFormatted: string;
  centerFormatted: string;
  maxFormatted: string;
  scalingNote: string;
  colorHex: string;
}

/**
 * Extrae y calcula los rangos numéricos reales y representados para la 4ª dimensión (Color)
 */
export function computeColorRange(
  colorMetric: string,
  scaling: ScalingType,
  nodes: { metrics: Record<string, number> }[]
): AxisRangeInfo {
  const colorHex = "#c084fc"; // Violeta / Púrpura 4ª Dimensión

  if (!nodes || nodes.length === 0) {
    const name = getMetricLabel(colorMetric);
    return {
      axisId: "4",
      axisKey: colorMetric,
      name,
      shortLabel: `4D: ${getMetricShortTitle(colorMetric)}`,
      minVal: 0,
      centerVal: 0,
      maxVal: 0,
      minFormatted: "0",
      centerFormatted: "0",
      maxFormatted: "0",
      scalingNote: "Sin datos",
      colorHex,
    };
  }

  // Resolver la clave real presente en los objetos de métricas (por si viene sin sufijo estadístico)
  const firstMetrics = nodes[0]?.metrics;
  let resolvedKey = colorMetric;
  if (firstMetrics && firstMetrics[resolvedKey] === undefined) {
    if (firstMetrics[`${colorMetric}_mean`] !== undefined) {
      resolvedKey = `${colorMetric}_mean`;
    } else {
      const candidate = Object.keys(firstMetrics).find(
        (k) => k === colorMetric || k.startsWith(`${colorMetric}_`)
      );
      if (candidate) resolvedKey = candidate;
    }
  }

  const vals = new Array<number>(nodes.length);
  for (let i = 0; i < nodes.length; i++) {
    vals[i] = nodes[i]?.metrics?.[resolvedKey] ?? 0;
  }
  const stats = scaleMetricArray(vals, scaling);

  let minVal = stats.minVal;
  let maxVal = stats.maxVal;
  let centerVal = (minVal + maxVal) / 2;
  let scalingNote = "Escala Lineal (Min - Max)";

  if (scaling === "robust") {
    minVal = stats.p05Val;
    maxVal = stats.p95Val;
    centerVal = (minVal + maxVal) / 2;
    scalingNote = "Escala Robusta (Percentiles 5% - 95%)";
  } else if (scaling === "logarithmic") {
    minVal = stats.minVal;
    maxVal = stats.maxVal;
    const spanLog = Math.log1p(Math.max(0, maxVal - minVal));
    centerVal = minVal + Math.expm1(spanLog * 0.5);
    scalingNote = "Escala Logarítmica (log1p)";
  }

  const name = getMetricLabel(resolvedKey);
  const shortLabel = `4D: ${getMetricShortTitle(resolvedKey)}`;

  return {
    axisId: "4",
    axisKey: resolvedKey,
    name,
    shortLabel,
    minVal,
    centerVal,
    maxVal,
    minFormatted: formatMetricValue(minVal, resolvedKey, true),
    centerFormatted: formatMetricValue(centerVal, resolvedKey, true),
    maxFormatted: formatMetricValue(maxVal, resolvedKey, true),
    scalingNote,
    colorHex,
  };
}

/**
 * Extrae y calcula los rangos numéricos reales y representados para un eje concreto (X, Y, Z o 4ª dimensión)
 */
export function computeAxisRange(
  axisId: "x" | "y" | "z" | "4",
  axisKey: string,
  algorithm: string,
  scaling: ScalingType,
  nodes: { metrics: Record<string, number> }[]
): AxisRangeInfo {
  if (axisId === "4") {
    return computeColorRange(axisKey, scaling, nodes);
  }

  const colorHex = axisId === "x" ? "#f43f5e" : axisId === "y" ? "#10b981" : "#38bdf8";

  if (algorithm === "manual") {
    // Resolver la clave real presente en los objetos de métricas (por si viene sin sufijo estadístico o con variación)
    const firstMetrics = nodes.length > 0 ? nodes[0]?.metrics : undefined;
    let resolvedKey = axisKey;
    if (firstMetrics && firstMetrics[resolvedKey] === undefined) {
      if (firstMetrics[`${axisKey}_mean`] !== undefined) {
        resolvedKey = `${axisKey}_mean`;
      } else {
        const candidate = Object.keys(firstMetrics).find(
          (k) => k === axisKey || k.startsWith(`${axisKey}_`)
        );
        if (candidate) resolvedKey = candidate;
      }
    }

    const vals = new Array<number>(nodes.length);
    for (let i = 0; i < nodes.length; i++) {
      vals[i] = nodes[i]?.metrics?.[resolvedKey] ?? 0;
    }
    const stats = scaleMetricArray(vals, scaling);

    let minVal = stats.minVal;
    let maxVal = stats.maxVal;
    let centerVal = (minVal + maxVal) / 2;
    let scalingNote = "Escala Lineal (Min - Max)";

    if (scaling === "robust") {
      minVal = stats.p05Val;
      maxVal = stats.p95Val;
      centerVal = (minVal + maxVal) / 2;
      scalingNote = "Escala Robusta (Percentiles 5% - 95%)";
    } else if (scaling === "logarithmic") {
      minVal = stats.minVal;
      maxVal = stats.maxVal;
      const spanLog = Math.log1p(Math.max(0, maxVal - minVal));
      centerVal = minVal + Math.expm1(spanLog * 0.5);
      scalingNote = "Escala Logarítmica (log1p)";
    }

    const name = getMetricLabel(resolvedKey);
    const shortLabel = `${axisId.toUpperCase()}: ${getMetricShortTitle(resolvedKey)}`;

    return {
      axisId,
      axisKey: resolvedKey,
      name,
      shortLabel,
      minVal,
      centerVal,
      maxVal,
      minFormatted: formatMetricValue(minVal, resolvedKey, true),
      centerFormatted: formatMetricValue(centerVal, resolvedKey, true),
      maxFormatted: formatMetricValue(maxVal, resolvedKey, true),
      scalingNote,
      colorHex,
    };
  }

  // Algoritmos de reducción de dimensionalidad (PCA, UMAP, t-SNE)
  const algoUpper = algorithm.toUpperCase();
  const dimIdx = axisId === "x" ? "1" : axisId === "y" ? "2" : "3";

  if (algorithm === "pca") {
    const name = `Componente Principal ${dimIdx} (PC ${dimIdx})`;
    const shortLabel = `${axisId.toUpperCase()}: PC ${dimIdx}`;
    return {
      axisId,
      axisKey: `pc_${dimIdx}`,
      name,
      shortLabel,
      minVal: -45.0,
      centerVal: 0.0,
      maxVal: 45.0,
      minFormatted: "-45 u",
      centerFormatted: "0 u",
      maxFormatted: "+45 u",
      scalingNote: "Espacio Latente PCA (Varianza Ortogonal)",
      colorHex,
    };
  }

  const name = `${algoUpper} Dimensión ${dimIdx} (${algoUpper} ${dimIdx})`;
  const shortLabel = `${axisId.toUpperCase()}: ${algoUpper} ${dimIdx}`;
  return {
    axisId,
    axisKey: `${algorithm}_${dimIdx}`,
    name,
    shortLabel,
    minVal: -45.0,
    centerVal: 0.0,
    maxVal: 45.0,
    minFormatted: "-45 u",
    centerFormatted: "0 u",
    maxFormatted: "+45 u",
    scalingNote: `Manifold No Lineal ${algoUpper} (Distancias Topológicas)`,
    colorHex,
  };
}
