import { ColormapName } from "../types";

export type RGB = [number, number, number];

export interface ColormapOption {
  id: ColormapName;
  label: string;
  description: string;
}

/**
 * Mapas de color temáticos únicos y distintivos (valores normalizados [0..1] por canal RGB).
 * Diseñados para máxima diferenciabilidad visual sobre el lienzo oscuro (Dark UI #0b0f19)
 * y resolución óptima en nubes de puntos de hasta 30.000 pistas.
 */
export const COLORMAP_OPTIONS: ColormapOption[] = [
  {
    id: "viridis",
    label: "Viridis",
    description: "Espectral natural perceptualmente uniforme (predeterminado)",
  },
  {
    id: "cyberpunk",
    label: "Cyberpunk",
    description: "Púrpura noche a fucsia vibrante, cian eléctrico y hielo láser",
  },
  {
    id: "inferno",
    label: "Inferno",
    description: "Vino volcánico a carmesí ardiente, oro puro y resplandor térmico",
  },
  {
    id: "ocean",
    label: "Ocean",
    description: "Azul abisal profundo a zafiro, turquesa marino y blanco polar",
  },
  {
    id: "sunset",
    label: "Sunset",
    description: "Índigo nocturno a ciruela aterciopelada, coral y champán dorado",
  },
  {
    id: "coolwarm",
    label: "Coolwarm",
    description: "Bipolar frío a cálido con centro neutro para análisis contrastivo",
  },
  {
    id: "rainbow",
    label: "Rainbow",
    description: "Espectro cromático continuo completo (arcoíris de violeta a rojo)",
  },
];

const COLORMAP_STOPS: Record<ColormapName, RGB[]> = {
  // 1. Viridis (Predeterminado · Perceptual Uniforme)
  viridis: [
    [0.267, 0.005, 0.329],
    [0.283, 0.141, 0.458],
    [0.254, 0.265, 0.530],
    [0.207, 0.372, 0.553],
    [0.164, 0.471, 0.558],
    [0.128, 0.567, 0.551],
    [0.135, 0.659, 0.518],
    [0.267, 0.749, 0.441],
    [0.478, 0.821, 0.318],
    [0.741, 0.873, 0.150],
    [0.993, 0.906, 0.144],
  ],

  // 2. Cyberpunk (Synthwave / Neón 80s)
  cyberpunk: [
    [0.120, 0.040, 0.280],
    [0.260, 0.050, 0.480],
    [0.460, 0.060, 0.620],
    [0.700, 0.080, 0.700],
    [0.900, 0.120, 0.620],
    [0.980, 0.220, 0.500],
    [0.820, 0.280, 0.820],
    [0.500, 0.400, 0.960],
    [0.160, 0.660, 0.980],
    [0.050, 0.900, 0.960],
    [0.750, 0.980, 1.000],
  ],

  // 3. Inferno (Fuego & Volcán / Alta Energía Acústica)
  inferno: [
    [0.160, 0.020, 0.100],
    [0.340, 0.040, 0.220],
    [0.540, 0.070, 0.250],
    [0.740, 0.140, 0.200],
    [0.880, 0.260, 0.120],
    [0.960, 0.420, 0.070],
    [0.980, 0.580, 0.040],
    [0.990, 0.740, 0.100],
    [0.980, 0.870, 0.280],
    [0.990, 0.950, 0.600],
    [1.000, 1.000, 0.920],
  ],

  // 4. Ocean (Abismo & Glaciar / Acuático Puro)
  ocean: [
    [0.040, 0.080, 0.220],
    [0.050, 0.150, 0.380],
    [0.060, 0.250, 0.540],
    [0.060, 0.380, 0.680],
    [0.080, 0.500, 0.780],
    [0.100, 0.640, 0.820],
    [0.140, 0.760, 0.840],
    [0.250, 0.860, 0.850],
    [0.450, 0.930, 0.880],
    [0.700, 0.970, 0.940],
    [0.940, 0.990, 1.000],
  ],

  // 5. Sunset (Crepúsculo & Coral / Luz Dorada)
  sunset: [
    [0.140, 0.050, 0.260],
    [0.280, 0.070, 0.360],
    [0.460, 0.090, 0.400],
    [0.650, 0.140, 0.380],
    [0.820, 0.220, 0.340],
    [0.930, 0.360, 0.300],
    [0.980, 0.520, 0.260],
    [0.980, 0.680, 0.300],
    [0.990, 0.820, 0.450],
    [0.990, 0.920, 0.680],
    [1.000, 0.980, 0.880],
  ],

  // 6. Coolwarm (Divergente Polar / Contraste Térmico Bipolar)
  coolwarm: [
    [0.180, 0.320, 0.850],
    [0.280, 0.460, 0.920],
    [0.420, 0.620, 0.960],
    [0.600, 0.760, 0.960],
    [0.780, 0.850, 0.940],
    [0.880, 0.860, 0.880],
    [0.940, 0.750, 0.720],
    [0.950, 0.580, 0.480],
    [0.920, 0.400, 0.300],
    [0.850, 0.180, 0.200],
    [0.720, 0.040, 0.140],
  ],

  // 7. Rainbow (Espectro Cromático Continuo / Arcoíris)
  rainbow: [
    [0.190, 0.070, 0.230],
    [0.220, 0.320, 0.730],
    [0.160, 0.540, 0.940],
    [0.110, 0.740, 0.860],
    [0.170, 0.860, 0.600],
    [0.420, 0.910, 0.300],
    [0.720, 0.880, 0.150],
    [0.930, 0.740, 0.120],
    [0.980, 0.500, 0.130],
    [0.930, 0.270, 0.120],
    [0.780, 0.100, 0.110],
  ],
};

export function sampleColormap(t: number, mapName: ColormapName): RGB {
  const stops = COLORMAP_STOPS[mapName] || COLORMAP_STOPS.viridis;
  const clamped = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0.5));
  const scaled = clamped * (stops.length - 1);
  const idx = Math.floor(scaled);
  const frac = scaled - idx;
  if (idx >= stops.length - 1) {
    return stops[stops.length - 1];
  }
  const c0 = stops[idx];
  const c1 = stops[idx + 1];
  return [
    c0[0] + (c1[0] - c0[0]) * frac,
    c0[1] + (c1[1] - c0[1]) * frac,
    c0[2] + (c1[2] - c0[2]) * frac,
  ];
}

export function getColormapCssGradient(mapName: ColormapName): string {
  const stops = COLORMAP_STOPS[mapName] || COLORMAP_STOPS.viridis;
  const parts = stops.map((rgb, i) => {
    const r = Math.round(rgb[0] * 255);
    const g = Math.round(rgb[1] * 255);
    const b = Math.round(rgb[2] * 255);
    const pct = Math.round((i / (stops.length - 1)) * 100);
    return `rgb(${r}, ${g}, ${b}) ${pct}%`;
  });
  return `linear-gradient(90deg, ${parts.join(", ")})`;
}
