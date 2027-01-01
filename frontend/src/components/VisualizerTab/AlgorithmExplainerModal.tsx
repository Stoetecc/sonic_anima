import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  BrainCircuit,
  CheckCircle2,
  Compass,
  Info,
  Music,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  X,
} from "lucide-react";
import { MANUAL_AXES_PRESETS, ManualAxesPreset } from "../../utils/scaling";

export type GuideTabId = "architecture" | "manual_axes";

interface AlgorithmExplainerModalProps {
  isOpen: boolean;
  onClose: () => void;
  initialTab?: GuideTabId;
  highlightMetric?: string;
  onApplyPreset?: (preset: ManualAxesPreset) => void;
  activePresetId?: string | null;
}

interface MetricGlossaryItem {
  key: string;
  name: string;
  category: "rhythm" | "dynamics" | "spectrum" | "harmonic" | "metadata";
  unit: string;
  formulaDescription: string;
  musicalMeaning: string;
  lowValueMeaning: string;
  highValueMeaning: string;
  typicalRange: string;
}

const METRICS_GLOSSARY: MetricGlossaryItem[] = [
  {
    key: "year",
    name: "Año de Lanzamiento (Época)",
    category: "metadata",
    unit: "Año del calendario [1950 – 2026+]",
    formulaDescription:
      "Metadato cronológico extraído de los tags nativos de audio (etiquetas ID3v2, Vorbis Comments, MP4/M4A) y enriquecido externamente mediante MusicBrainz y Last.fm.",
    musicalMeaning:
      "Sitúa la pista en su contexto temporal e histórico. Esencial para explorar galaxias cronológicas y analizar la evolución de técnicas de mezcla, compresión y modas estéticas década a década.",
    lowValueMeaning: "1950 – 1980: Grabaciones analógicas tempranas en cinta magnética, consolas vintage, mayor rango dinámico natural y menor saturación digital.",
    highValueMeaning: "2015 – 2026+: Producciones contemporáneas in-the-box, mayor brillo acústico, sub-graves densos y masterizaciones hiper-competitivas.",
    typicalRange: "1950 – 2026",
  },
  {
    key: "duration_sec",
    name: "Duración",
    category: "metadata",
    unit: "Segundos (s)",
    formulaDescription: "Longitud temporal total del archivo decodificado.",
    musicalMeaning:
      "Permite separar cortes breves de temas estándar de radio y extensas composiciones orquestales o progresivas.",
    lowValueMeaning: "< 90 s: Intros, interludios, samples de DJ o pistas punk ultra cortas.",
    highValueMeaning: "> 420 s (7+ min): Suites de rock progresivo, música clásica, sets continuos o extended mixes.",
    typicalRange: "120 – 360 s (2 a 6 min)",
  },
  {
    key: "bpm",
    name: "BPM / Tempo (Beat This! IA)",
    category: "rhythm",
    unit: "Pulsaciones por minuto (BPM)",
    formulaDescription:
      "Inferencia neuronal del modelo fundacional Beat This! (Rotary Transformer en GPU CUDA con FP16, CPJKU ISMIR 2024), inmune a errores de octava (2x/0.5x) en Vaporwave, Barber Beats o Metal extremo. Fallback a autocorrelación Librosa.",
    musicalMeaning:
      "Velocidad de la canción. Determina la energía bailable, el pulso motor y el paso del tiempo de la pista.",
    lowValueMeaning: "60-90 BPM: Baladas, ambient, lo-fi hip hop, downtempo o doom metal.",
    highValueMeaning: ">150 BPM: Drum & bass, hardcore, punk rock, thrash metal, speed techno.",
    typicalRange: "60 – 180 BPM",
  },
  {
    key: "beat_stability",
    name: "Estabilidad del Pulso (Beat This! IA)",
    category: "rhythm",
    unit: "Índice de consistencia [0.0 – 1.0]",
    formulaDescription:
      "Cálculo robusto sobre los intervalos entre pulsos (IBI) detectados por Beat This!: 1.0 - (IQR_IBI / Mediana_IBI), con eliminación de outliers rítmicos.",
    musicalMeaning:
      "Evalúa qué tan estricto y metronómico es el tempo. Discrimina con total nitidez entre ritmos electrónicos secuenciados por reloj MIDI y baterías humanas acústicas con variaciones expresivas de swing o rubato.",
    lowValueMeaning: "< 0.65: Baterías acústicas humanas, jazz con swing pronunciado, rubato clásico o interpretaciones en vivo sin claqueta.",
    highValueMeaning: "> 0.90: Música electrónica secuenciada (techno, synthwave, drum & bass, trap, pop) con tempo matemáticamente constante.",
    typicalRange: "0.50 – 0.99",
  },
  {
    key: "beats_per_bar",
    name: "Pulsos por Compás (Time Signature)",
    category: "rhythm",
    unit: "Pulsos / Compás [2.0 – 16.0]",
    formulaDescription:
      "Detección neuronal simultánea de compases (downbeats) y pulsos (beats) mediante Beat This! sin plantillas rígidas 4/4, calculando la moda estadística de pulsos contenidos por compás.",
    musicalMeaning:
      "Indica la signatura rítmica o compás dominante de la composición (ej. 3 para valses o baladas en 3/4 o 6/8; 4 para el cuaternario clásico pop/rock/electrónica; 5 o 7 para compases amalgama impares).",
    lowValueMeaning: "2.0 – 3.0: Compases binarios rápidos (2/4), compases ternarios (3/4), valses, baladas en 6/8 o jazz tradicional en 3/4.",
    highValueMeaning: "5.0 – 7.0+: Compases impares o asimétricos (5/4, 7/8, 9/8, 11/8) habituales en math rock, rock/metal progresivo, djent o jazz fusión.",
    typicalRange: "2.0 – 8.0 (Moda estándar: 4.0)",
  },
  {
    key: "meter_complexity",
    name: "Complejidad Métrica (Prog / Tool)",
    category: "rhythm",
    unit: "Índice de polirritmia [0.0 – 1.0]",
    formulaDescription:
      "Ponderación no lineal entre la tasa de alternancia de compases contiguos (compás[i] ≠ compás[i+1]), entropía de medidas métricas distintas y penalización positiva por firmas de tiempo no convencionales.",
    musicalMeaning:
      "Evalúa la presencia de firmas de tiempo alternantes, polirritmias y síncopas métricas complejas (característico de bandas como Tool, King Crimson, Rush o Dream Theater frente a la música comercial).",
    lowValueMeaning: "< 0.15: Estructura rítmica fija, regular y predecible de compás continuo (4/4 clásico de radio, EDM, pop o reggaeton).",
    highValueMeaning: "> 0.45: Cambios continuos de métrica (ej. alternar 7/8 con 5/8), breaks complejos y patrones rítmicos asimétricos.",
    typicalRange: "0.00 – 0.85",
  },
  {
    key: "onset_density_per_sec",
    name: "Densidad de Golpes (Onsets/s)",
    category: "rhythm",
    unit: "Ataques / segundo (onsets/s)",
    formulaDescription:
      "Total de eventos y ataques acústicos detectados por la primera derivada espectral dividido por la duración decodificada de la pista: N_onsets / Duración.",
    musicalMeaning:
      "Mide la cadencia y cantidad de notas o impactos rítmicos por segundo. Separa piezas serenas y espaciosas de canciones vertiginosas cargadas de notas o percusión continua.",
    lowValueMeaning: "< 1.5 onsets/s: Pistas lentas y minimalistas: ambient, pasajes sostenidos de cuerdas, piano contemplativo o baladas desnudas.",
    highValueMeaning: "> 4.5 onsets/s: Pistas con alta actividad de notas: solos de guitarra a gran velocidad, breakcore, drum & bass con cajas sincopadas, blast beats de metal.",
    typicalRange: "1.0 – 8.0 onsets/s",
  },
  {
    key: "onset_strength_mean",
    name: "Fuerza de Transitorios (Onsets)",
    category: "rhythm",
    unit: "Adimensional",
    formulaDescription:
      "Intensidad de la primera derivada espectral que detecta aumentos súbitos de energía en el ataque de notas o golpes de instrumentos.",
    musicalMeaning:
      "Evalúa qué tan marcados, definidos y contundentes son los ataques de notas e instrumentos en la mezcla.",
    lowValueMeaning: "Música fluida con ataques lentos: cuerdas frotadas, pads ambientales, coros con reverberación larga.",
    highValueMeaning: "Música con ataques secos e instantáneos: percusión acústica, slap bass, guitarras punteadas con púa.",
    typicalRange: "0.5 – 3.5",
  },
  {
    key: "rms_energy_mean",
    name: "Energía RMS (Media)",
    category: "dynamics",
    unit: "Amplitud cuadrática continua [0.0 – 1.0]",
    formulaDescription:
      "Raíz cuadrada del promedio cuadrático de las muestras de audio en ventanas temporales: RMS = √( Σ x[n]² / N ). Mide la potencia acústica continua.",
    musicalMeaning:
      "La 'fuerza' o peso sónico medio de la canción. Representa el volumen percibido antes de considerar la curva del oído.",
    lowValueMeaning: "< 0.08: Pasajes delicados, piano solo, guitarras acústicas o ambient silencioso.",
    highValueMeaning: "> 0.25: Paredes de sonido densas, rock pesado, EDM con compresión agresiva o trap moderno.",
    typicalRange: "0.05 – 0.35",
  },
  {
    key: "rms_energy_std",
    name: "Variación Dinámica RMS (Desv. Est.)",
    category: "dynamics",
    unit: "Desviación estándar de RMS",
    formulaDescription:
      "Desviación estándar de los valores RMS en los distintos bloques temporales de la canción.",
    musicalMeaning:
      "Mide si la pista tiene cambios bruscos de intensidad o si mantiene un volumen absolutamente plano de inicio a fin.",
    lowValueMeaning: "Volumen uniforme y constante a lo largo de todo el tema (ej. synthwave o minimal techno).",
    highValueMeaning: "Gran contraste emocional: intros silenciosas seguidas de explosiones sonoras (ej. post-rock, clásica, build-ups de EDM).",
    typicalRange: "0.01 – 0.15",
  },
  {
    key: "dynamic_range_db",
    name: "Rango Dinámico (dB P90-P10)",
    category: "dynamics",
    unit: "Decibelios (dB)",
    formulaDescription:
      "Diferencia logarítmica en dB entre el Percentil 90 (momentos de máxima sonoridad) y el Percentil 10 (momentos de reposo acústico).",
    musicalMeaning:
      "Indica el grado de compresión en la mezcla y mastering. Permite detectar de inmediato la 'Guerra del Volumen' (Loudness War).",
    lowValueMeaning: "< 8 dB: Mezclas hipercomprimidas, aplastadas por limitadores modernos para sonar fuerte en la radio.",
    highValueMeaning: "> 16 dB: Grabaciones audiófilas, música orquestal, jazz clásico y vinilos donde se preserva la respiración dinámica.",
    typicalRange: "5 – 24 dB",
  },
  {
    key: "crest_factor_db",
    name: "Factor de Cresta (Crest Factor)",
    category: "dynamics",
    unit: "Decibelios (dB)",
    formulaDescription:
      "Ratio en dB entre el pico de amplitud máximo absoluto y el nivel RMS promedio: 20 · log10(Pico / RMS).",
    musicalMeaning:
      "Evalúa la presencia de transitorios limpios (golpes de baqueta sin mutilar) frente a una señal recortada o saturada.",
    lowValueMeaning: "Señal saturada, saturadores a válvulas o limitación estricta de brickwall.",
    highValueMeaning: "Baterías vivas, instrumentos de percusión con ataque puro y dinámicas intactas.",
    typicalRange: "8 – 20 dB",
  },
  {
    key: "lufs_integrated_approx",
    name: "Sonoridad Integrada (LUFS aprox.)",
    category: "dynamics",
    unit: "LUFS (Loudness Units Full Scale)",
    formulaDescription:
      "Aproximación del estándar ITU-R BS.1770 / EBU R128 que aplica filtros de ponderación K (curva psicoacústica del oído humano) para estimar la sonoridad integrada percibida.",
    musicalMeaning:
      "El estándar actual de la industria para normalizar música en Spotify, Apple Music y YouTube.",
    lowValueMeaning: "-24 a -18 LUFS: Música clásica, vinilos tradicionales o grabaciones de campo.",
    highValueMeaning: "-9 a -5 LUFS: Masterizaciones comerciales hiper-competitivas de club y pop.",
    typicalRange: "-24 a -6 LUFS (Target streaming: -14 LUFS)",
  },
  {
    key: "spectral_centroid_mean",
    name: "Centroide Espectral (Brillo en Hz)",
    category: "spectrum",
    unit: "Hertz (Hz)",
    formulaDescription:
      "El centro de masa o baricentro del espectro frecuencial: f_c = ( Σ f · S[f] ) / ( Σ S[f] ). Mide el punto donde se equilibra la energía de frecuencias graves y agudas.",
    musicalMeaning:
      "Determina el brillo tímbrico del sonido: si una canción suena oscura/cálida o aguda/chillona.",
    lowValueMeaning: "< 1.400 Hz: Sonido oscuro, cálido, apagado, con predominio de sub-bajos, contrabajos o grabaciones lo-fi vintage.",
    highValueMeaning: "> 3.200 Hz: Sonido brillante, cortante, con presencia de hi-hats metálicos, sintetizadores de sierra, guitarras crujientes o platillos.",
    typicalRange: "800 – 4.500 Hz",
  },
  {
    key: "spectral_centroid_std",
    name: "Variación del Brillo (Desv. Est. Centroide)",
    category: "spectrum",
    unit: "Hertz (Hz)",
    formulaDescription:
      "Desviación estándar temporal del centroide espectral calculada a lo largo de las sucesivas ventanas STFT de la pista.",
    musicalMeaning:
      "Evalúa si el timbre acústico mantiene un color estático o si experimenta grandes modulaciones, aperturas de filtro (filter sweeps) o contrastes de instrumentación entre secciones.",
    lowValueMeaning: "< 250 Hz: Coloración tímbrica homogénea y constante durante toda la canción (ej. cuarteto de cuerdas acústico o synthwave plano).",
    highValueMeaning: "> 800 Hz: Modulaciones tímbricas pronunciadas: barridos de filtro de corte agresivos, entradas súbitas de distorsión/platos o solos agudos brillantes.",
    typicalRange: "150 – 1.200 Hz",
  },
  {
    key: "spectral_rolloff_mean",
    name: "Rolloff Espectral (85%)",
    category: "spectrum",
    unit: "Hertz (Hz)",
    formulaDescription:
      "Frecuencia límite por debajo de la cual se concentra el 85% de toda la energía del espectro de Fourier.",
    musicalMeaning:
      "Indica hasta qué rango de frecuencias se extiende activamente el contenido sonoro de la pista.",
    lowValueMeaning: "< 3.000 Hz: Producción con corte de agudos, filtros analógicos o grabaciones en cinta antiguas.",
    highValueMeaning: "> 7.500 Hz: Mezcla moderna con extensión de agudos completa, 'aire' de estudio y percusión brillante.",
    typicalRange: "2.000 – 11.000 Hz",
  },
  {
    key: "zero_crossing_rate_mean",
    name: "Tasa de Cruces por Cero (ZCR)",
    category: "spectrum",
    unit: "Cruces / muestra [0.0 – 1.0]",
    formulaDescription:
      "Número de veces que la señal de audio atraviesa el eje horizontal de amplitud cero en un intervalo de tiempo.",
    musicalMeaning:
      "Distingue sonidos tonales continuos de ruidos aperiódicos, fricativas y percusión con platillos o distorsión.",
    lowValueMeaning: "< 0.04: Sonidos periódicos y graves: líneas de bajo, notas de sintetizador suaves o violonchelo.",
    highValueMeaning: "> 0.12: Ruido, platos de batería, guitarras con fuzz, chasquidos o consonantes explosivas.",
    typicalRange: "0.02 – 0.20",
  },
  {
    key: "spectral_bandwidth_mean",
    name: "Ancho de Banda Espectral",
    category: "spectrum",
    unit: "Hertz (Hz)",
    formulaDescription:
      "Varianza cuadrática de las frecuencias ponderadas alrededor del centroide espectral.",
    musicalMeaning:
      "Indica si la energía espectral está concentrada en una banda estrecha o si cubre un rango amplio y pleno.",
    lowValueMeaning: "Sonido tonal y concentrado (un instrumento solista o una flauta).",
    highValueMeaning: "Sonido masivo y rico que llena todo el espectro acústico (orquesta completa, guitarras en capas masivas).",
    typicalRange: "1.200 – 4.000 Hz",
  },
  {
    key: "spectral_flatness_mean",
    name: "Planitud Espectral (Ruido vs Tono)",
    category: "spectrum",
    unit: "Ratio adimensional [0.0 – 1.0]",
    formulaDescription:
      "Ratio entre la media geométrica y la media aritmética del espectro de potencia. En ruido blanco es 1.0; en un tono sinusoidal puro es 0.0.",
    musicalMeaning:
      "Mide si el sonido se compone de notas musicales armónicas o si se aproxima al ruido blanco / distorsión.",
    lowValueMeaning: "< 0.01: Sonido altamente musical, melódico, con notas armónicas claras y bien definidas.",
    highValueMeaning: "> 0.08: Sonido ruidoso, distorsionado, cajas de percusión metálicas, efectos de viento o ruido ambiental.",
    typicalRange: "0.001 – 0.10",
  },
  {
    key: "harmonic_ratio",
    name: "Ratio Armónico (HPSS)",
    category: "harmonic",
    unit: "Proporción porcentual [0.0 – 1.0]",
    formulaDescription:
      "Porcentaje de la señal que corresponde a componentes tonales continuos en el tiempo, extraído mediante Separación de Fuentes Armónico-Percusivas (HPSS).",
    musicalMeaning:
      "Mide el peso relativo de las notas melódicas, voces, cuerdas, acordes y sintetizadores frente a la base rítmica.",
    lowValueMeaning: "< 0.35: Música puramente percusiva, ritmos de batería secos, breakbeats o percusión tribal.",
    highValueMeaning: "> 0.75: Música melódica y ambiental, baladas vocales, clásica, arpas o piezas sinfónicas sin batería.",
    typicalRange: "0.20 – 0.90",
  },
  {
    key: "percussive_ratio",
    name: "Ratio Percusivo (HPSS)",
    category: "harmonic",
    unit: "Proporción porcentual [0.0 – 1.0]",
    formulaDescription:
      "Porcentaje de la señal que corresponde a transitorios verticales e impactos rítmicos rápidos en el tiempo (el complemento de la señal armónica: Percusivo = 1 - Armónico).",
    musicalMeaning:
      "Mide la preponderancia de golpes rítmicos, cajas, bombos, hi-hats y clicks en la pista musical.",
    lowValueMeaning: "< 0.25: Temas sin base rítmica de batería o con percusión muy lejana y suave.",
    highValueMeaning: "> 0.65: Techno, drum & bass, hip hop boom-bap, metal rápido y música de club de alta pegada.",
    typicalRange: "0.10 – 0.80",
  },
  {
    key: "clap_temporal_variation",
    name: "Evolución Semántica (LAION-CLAP)",
    category: "harmonic",
    unit: "Dispersión latente [0.0 – 1.0]",
    formulaDescription:
      "Distancia coseno media entre los embeddings de 512 dimensiones extraídos en diferentes segmentos de la misma pista (inicio, nudo y desenlace).",
    musicalMeaning:
      "Mide si la canción cambia de estilo musical a lo largo de su duración o si se mantiene constante.",
    lowValueMeaning: "Tema uniforme que mantiene la misma vibra, instrumentación y sonido durante toda la pista.",
    highValueMeaning: "Canción con giros estilísticos, cambios bruscos de género, solos instrumentales contrastantes o breakdowns radicales.",
    typicalRange: "0.05 – 0.45",
  },
  {
    key: "vocal_score",
    name: "Presencia Vocal (IA / Acústica)",
    category: "harmonic",
    unit: "Proporción [0.0 – 1.0 / 0% – 100%]",
    formulaDescription:
      "Ensamble híbrido: Similitud contrastada Zero-Shot en LAION-CLAP ('instrumental soundtrack' vs 'singing vocals') + ratio de energía armónica en formantes de la voz humana (300 Hz – 3.4 kHz) y atajo por tags.",
    musicalMeaning:
      "Distingue canciones cantadas de piezas puramente instrumentales. Ideal para colocar en un eje y separar música vocal de soundtracks o electrónica instrumental.",
    lowValueMeaning: "< 0.20: Pistas 100% instrumentales, sin voces humanas (soundtracks, ambient, techno, synthwave, post-rock).",
    highValueMeaning: "> 0.65: Canciones protagonizadas por el cantante, rap, pop lírico y pistas con coros dominantes.",
    typicalRange: "0.00 – 1.00",
  },
  {
    key: "camelot_number",
    name: "Rueda de Camelot (Círculo de Quintas)",
    category: "harmonic",
    unit: "Horas Camelot [1.0 – 12.0]",
    formulaDescription:
      "Posición en el círculo de quintas (1 a 12 horas) derivado de la correlación tonal Krumhansl-Schmuckler sobre los 12 semitonos de Chroma.",
    musicalMeaning:
      "Organiza la música siguiendo la afinidad armónica natural para mezclas DJ sin disonancia (1 = Sol#/Si, 8 = Do/La, etc.).",
    lowValueMeaning: "Tonalidades en la zona 1h a 4h de la rueda (ej. Fa#, Do#, Sol#).",
    highValueMeaning: "Tonalidades en la zona 9h a 12h de la rueda (ej. Sol, Re, La, Mi).",
    typicalRange: "1.0 – 12.0 h",
  },
  {
    key: "tonal_mode",
    name: "Modo Tonal (Mayor vs Menor)",
    category: "harmonic",
    unit: "Binario / Modo [1.0 = Mayor, 0.0 = Menor]",
    formulaDescription:
      "Clasificación mediante correlación de Pearson frente a las plantillas arquetípicas Mayor vs Menor de Krumhansl-Schmuckler.",
    musicalMeaning:
      "Separa canciones luminosas y abiertas (Mayores) de canciones melancólicas, introspectivas o sombrías (Menores).",
    lowValueMeaning: "0.0: Escalas Menores (tristeza, introspección, tensión armónica).",
    highValueMeaning: "1.0: Escalas Mayores (brillo, alegría, resolución y apertura).",
    typicalRange: "0.0 ó 1.0",
  },
  {
    key: "key_correlation",
    name: "Definición Tonal (Confianza Armónica)",
    category: "harmonic",
    unit: "Coeficiente de correlación [0.0 – 1.0]",
    formulaDescription:
      "Coeficiente de Pearson máximo entre el perfil cromático de la canción y la mejor escala musical ajustada.",
    musicalMeaning:
      "Evalúa qué tan pura y clara es la armonía tonal frente a ruidos atonales, texturas percusivas o disonancias complejas.",
    lowValueMeaning: "< 0.40: Música atonal, noise, percusión pura sin afinación clara o disonancia experimental.",
    highValueMeaning: "> 0.75: Armonía tonal definida y nítida (pop, clásica tonal, jazz melódico).",
    typicalRange: "0.30 – 0.90",
  },
  {
    key: "tonal_strength",
    name: "Claridad Tonal (Fuerza Cromática)",
    category: "harmonic",
    unit: "Ratio adimensional [1.0 – 6.0]",
    formulaDescription:
      "Ratio de prominencia cromática: valor máximo del vector de 12 semitonos de Chroma dividido por su promedio aritmético: max(Chroma) / (mean(Chroma) + 1e-8).",
    musicalMeaning:
      "Determina la nitidez y preponderancia de la nota tónica fundamental frente a las demás. Revela si la canción tiene un centro tonal indiscutible o si la energía armónica está repartida en disonancias complejas.",
    lowValueMeaning: "< 1.8: Armonías complejas y difusas: acordes de jazz extendidos (9ª, 11ª, 13ª), clusters atonales contemporáneos, ambient abstracto o ruido.",
    highValueMeaning: "> 3.2: Tonalidad limpia y directa: potentes líneas de bajo marcadas, notas pedal sostenidas, sintetizadores solistas monofónicos o pop tonal melódico.",
    typicalRange: "1.5 – 4.5",
  },
];

export const AlgorithmExplainerModal: React.FC<AlgorithmExplainerModalProps> = ({
  isOpen,
  onClose,
  initialTab = "architecture",
  highlightMetric,
  onApplyPreset,
  activePresetId,
}) => {
  const [activeTab, setActiveTab] = useState<GuideTabId>(initialTab);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [selectedCategory, setSelectedCategory] = useState<string>("all");

  useEffect(() => {
    if (isOpen) {
      setActiveTab(initialTab);
    }
  }, [isOpen, initialTab]);

  // Cerrar modal al presionar la tecla Escape
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && isOpen) {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, onClose]);

  const filteredMetrics = useMemo(() => {
    return METRICS_GLOSSARY.filter((m) => {
      const matchesSearch =
        searchQuery === "" ||
        m.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
        m.key.toLowerCase().includes(searchQuery.toLowerCase()) ||
        m.musicalMeaning.toLowerCase().includes(searchQuery.toLowerCase()) ||
        m.unit.toLowerCase().includes(searchQuery.toLowerCase());

      const matchesCat = selectedCategory === "all" || m.category === selectedCategory;
      return matchesSearch && matchesCat;
    });
  }, [searchQuery, selectedCategory]);

  if (!isOpen) return null;

  return (
    <div className="algo-modal-backdrop vts-soul-theme" onClick={onClose}>
      <div
        className="algo-modal-window"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-labelledby="algo-modal-title"
      >
        <div className="vts-accent-bar" />
        {/* Cabecera del Modal */}
        <div className="algo-modal-header">
          <div className="algo-modal-title-group">
            <div className="algo-modal-badge">
              <Sparkles size={14} /> Guía del Mapa Musical
            </div>
            <h2 id="algo-modal-title">Cómo se construye tu Mapa 3D y Ejes Manuales</h2>
            <p className="algo-modal-sub">
              Comprende cómo se fusionan acústica, armonía y estilo en UMAP + Constelaciones, o explora métricas físicas en Ejes Manuales.
            </p>
          </div>
          <button
            type="button"
            className="algo-modal-close"
            onClick={onClose}
            title="Cerrar guía (Esc)"
          >
            <X size={20} />
          </button>
        </div>

        {/* Barra de pestañas unificada (2 pestañas) */}
        <div className="algo-modal-tabs">
          <button
            type="button"
            className={`algo-tab-btn ${activeTab === "architecture" ? "active" : ""}`}
            onClick={() => setActiveTab("architecture")}
          >
            <BrainCircuit size={16} />
            <span>UMAP, Espacio Ultra-Híbrido &amp; Constelaciones</span>
          </button>

          <button
            type="button"
            className={`algo-tab-btn ${activeTab === "manual_axes" ? "active" : ""}`}
            onClick={() => setActiveTab("manual_axes")}
          >
            <SlidersHorizontal size={16} />
            <span>Ejes Manuales: Presets y Glosario</span>
          </button>
        </div>

        {/* Contenido del Modal con Scroll */}
        <div className="algo-modal-body">
          {/* =========================================================================
              PESTAÑA 1: ARQUITECTURA UNIFICADA (UMAP + ULTRA-HÍBRIDO + CONSTELACIONES)
             ========================================================================= */}
          {activeTab === "architecture" && (
            <div className="algo-content-section">
              <div className="info-banner-box">
                <Info size={20} className="info-icon" />
                <div>
                  <strong className="info-banner-title">¿Cómo funciona el mapa de Constelaciones IA?</strong>
                  <p>
                    Cada canción de tu biblioteca se describe mediante atributos físicos y neuronales
                    que se normalizan y proyectan en 3D para agrupar regiones densas por afinidad musical.
                  </p>
                  <div className="info-banner-flow">
                    <span className="info-flow-chip">
                      <span className="info-flow-chip-label">1.</span> DSP Físico · MERT 1024D · LAION-CLAP 512D
                    </span>
                    <span className="info-flow-arrow" aria-hidden="true">→</span>
                    <span className="info-flow-chip">
                      <span className="info-flow-chip-label">2.</span> Escalado Robusto (IQR)
                    </span>
                    <span className="info-flow-arrow" aria-hidden="true">→</span>
                    <span className="info-flow-chip">
                      <span className="info-flow-chip-label">3.</span> Proyección 3D UMAP
                    </span>
                    <span className="info-flow-arrow" aria-hidden="true">→</span>
                    <span className="info-flow-chip">
                      <span className="info-flow-chip-label">4.</span> Constelaciones Sonoras
                    </span>
                  </div>
                </div>
              </div>

              {/* Bloque UMAP */}
              <div className="algo-card featured-algo-card" style={{ marginBottom: "1rem" }}>
                <div className="algo-card-header">
                  <div className="badge-featured-tag">Motor Topológico Fijo</div>
                  <span className="algo-pill algo-pill-umap">No Lineal · Topológico</span>
                  <h3>UMAP (Uniform Manifold Approximation and Projection)</h3>
                  <div className="algo-card-fullname">
                    Preserva vecindarios locales y puentes globales entre estilos
                  </div>
                </div>
                <div className="algo-card-body">
                  <p className="algo-lead">
                    UMAP proyecta el espacio multidimensional de tu música en coordenadas 3D conservando
                    tanto los <strong>cúmulos locales</strong> de canciones afines como las{" "}
                    <strong>distancias globales</strong> y transiciones entre géneros.
                  </p>
                  <div className="algo-detail-item">
                    <strong>¿Cómo funciona?</strong>
                    <p>
                      Basado en geometría riemanniana y topología algebraica difusa. Asume que las
                      canciones descansan sobre una variedad matemática continua y construye un grafo
                      de vecindad ponderado (<em>fuzzy simplicial set</em>) para mantener la estructura
                      real de tu colección en 3D.
                    </p>
                  </div>
                  <div className="algo-detail-item">
                    <strong className="text-success">Por qué se usa como motor único:</strong>
                    <ul>
                      <li>
                        <strong>Estructura global preservada:</strong> Si un grupo de Jazz conecta con el
                        Blues y la Electrónica downtempo, UMAP respeta esos puentes en el espacio.
                      </li>
                      <li>Rápido y escalable a decenas de miles de pistas en caché local (0 ms al abrir).</li>
                      <li>Muestra transiciones continuas y caminos naturales entre constelaciones.</li>
                    </ul>
                  </div>
                </div>
              </div>

              {/* Los 3 Pilares del Espacio Ultra-Híbrido */}
              <div className="featurespace-grid">
                {/* DSP FÍSICO */}
                <div className="featurespace-card">
                  <div className="featurespace-badge dsp-badge">
                    <Activity size={15} /> Pilar 1: Física Acústica e Ingeniería (33.3%)
                  </div>
                  <h3>DSP Físico (Digital Signal Processing)</h3>
                  <div className="featurespace-subtitle">
                    Métricas matemáticas deterministas calculadas sobre la onda sonora
                  </div>

                  <p className="featurespace-desc">
                    El Procesamiento Digital de Señales analiza el audio aplicando matemáticas puras:
                    Transformada Rápida de Fourier (STFT), análisis temporal de envolvente, bancos de filtros
                    Butterworth de 20 Hz a 16 kHz y separación de fuentes armónico-percusivas (HPSS) acelerada en GPU.
                  </p>

                  <div className="featurespace-block">
                    <h4>Propiedades acústicas que extrae:</h4>
                    <ul className="bullet-list">
                      <li><strong>Ritmo y Velocidad:</strong> Tempo en BPM, seguimiento de pulsos, densidad de onsets por segundo.</li>
                      <li><strong>Potencia y Dinámica:</strong> Energía RMS, Rango Dinámico (P90-P10 en dB), Factor de Cresta, sonoridad integrada LUFS aproximada.</li>
                      <li><strong>Timbre y Frecuencia:</strong> Centroide espectral (brillo en Hz), Rolloff (85%), Ancho de banda espectral, Coeficientes Cepstrales MFCCs (1..20).</li>
                      <li><strong>Componentes GPU:</strong> Ratios armónico y percusivo exactos vía HPSS en CUDA y ratio de energía ultrasónica.</li>
                    </ul>
                  </div>

                  <div className="pros-cons-grid">
                    <div className="pro-box">
                      <strong className="text-success"><CheckCircle2 size={14} /> Aporte al Ultra-Híbrido:</strong>
                      <p>
                        Aporta rigor físico milimétrico: asegura que las canciones dentro de un mismo
                        cúmulo compartan velocidad, pegada y balance de frecuencias.
                      </p>
                    </div>
                  </div>
                </div>

                {/* MERT FUNDACIONAL ACÚSTICO */}
                <div className="featurespace-card">
                  <div className="featurespace-badge" style={{ background: "rgba(168, 85, 247, 0.2)", color: "#c084fc", border: "1px solid rgba(168, 85, 247, 0.4)" }}>
                    <Music size={15} /> Pilar 2: Armonía &amp; Composición (33.3%)
                  </div>
                  <h3>MERT (Music Transformer 1024D)</h3>
                  <div className="featurespace-subtitle">
                    Modelo fundacional acústico entrenado en 160.000 h de música polifónica
                  </div>

                  <p className="featurespace-desc">
                    MERT (Music Evaluation and Representation Transformer) fue concebido exclusivamente
                    para comprender teoría musical: progresión de acordes, tonalidad y texturas polifónicas
                    con Constant-Q Transform (CQT) y 24 capas transformer neuronales.
                  </p>

                  <div className="featurespace-block">
                    <h4>Estructuras musicales que decodifica:</h4>
                    <ul className="bullet-list">
                      <li><strong>Tonalidad y Modulaciones:</strong> Detecta progresiones armónicas complejas, disonancias y acordes añadidos.</li>
                      <li><strong>Textura Polifónica:</strong> Captura la interacción entre múltiples instrumentos simultáneos y contrapuntos.</li>
                      <li><strong>Clustering Compositivo:</strong> Agrupa por familias musicales y arreglos polifónicos con máxima precisión.</li>
                    </ul>
                  </div>

                  <div className="pros-cons-grid">
                    <div className="pro-box">
                      <strong className="text-success"><CheckCircle2 size={14} /> Aporte al Ultra-Híbrido:</strong>
                      <p>
                        Genera afinidad de tonalidad y acordes, evitando que canciones disonantes se
                        mezclen aunque tengan el mismo BPM.
                      </p>
                    </div>
                  </div>
                </div>

                {/* IA CLAP */}
                <div className="featurespace-card">
                  <div className="featurespace-badge ai-badge">
                    <Sparkles size={15} /> Pilar 3: Semántica, Vibe y Género (33.3%)
                  </div>
                  <h3>IA CLAP (LAION-CLAP 512D)</h3>
                  <div className="featurespace-subtitle">
                    Contrastive Language-Audio Pretraining (Embedding Neuronal 512D)
                  </div>

                  <p className="featurespace-desc">
                    CLAP es un modelo neuronal transformador multimodal (HTSAT) entrenado con cientos de miles de horas
                    de música y lenguaje natural. Al escuchar la pista, proyecta su contenido a un espacio latente
                    continuo de <strong>512 dimensiones</strong> alineado semánticamente con conceptos textuales.
                  </p>

                  <div className="featurespace-block">
                    <h4>Cualidades artísticas que comprende:</h4>
                    <ul className="bullet-list">
                      <li><strong>Instrumentación y Arreglos:</strong> Reconoce si tocan guitarras distorsionadas, piano de cola, cuerdas o cajas 808.</li>
                      <li><strong>Género y Estilo Musical:</strong> Agrupa por afinidad estilística (Shoegaze, Deep House, Bebop Jazz, Death Metal, etc.).</li>
                      <li><strong>Vibra, Atmósfera y Emoción:</strong> Percibe cualidades como sonido «oscuro», «eufórico», «melancólico» o «cinemático».</li>
                      <li><strong>Bautizado Zero-Shot:</strong> Permite bautizar las constelaciones automáticamente contrastando con arquetipos de texto.</li>
                    </ul>
                  </div>

                  <div className="pros-cons-grid">
                    <div className="pro-box">
                      <strong className="text-success"><CheckCircle2 size={14} /> Aporte al Ultra-Híbrido:</strong>
                      <p>
                        Mapea la música tal como la percibe el cerebro humano: genera los grandes continentes
                        de estilo, género y textura de producción.
                      </p>
                    </div>
                  </div>
                </div>
              </div>

              {/* Fusión Ultra-Híbrida + Constelaciones */}
              <div className="hybrid-banner">
                <div className="hybrid-header">
                  <div className="hybrid-title-row">
                    <ShieldCheck size={24} className="text-success" />
                    <div>
                      <h3>Fusión Ultra-Híbrida 360° + Constelaciones Sonoras</h3>
                      <p>Escalado Robusto (IQR) · 33.3% Física DSP + 33.3% Armonía MERT + 33.3% Semántica CLAP</p>
                    </div>
                  </div>
                  <span className="badge-tag tag-cyan">Estándar Canónico</span>
                </div>

                <div className="hybrid-body">
                  <p>
                    El motor normaliza mediante <strong>Escalado Robusto (IQR, percentiles 5%-95%)</strong> para
                    que los valores extremos no aplasten el mapa, y divide cada bloque por la raíz cuadrada de su
                    dimensión (√N) garantizando varianza equivalente entre física, armonía y semántica.
                  </p>
                  <div className="hybrid-steps-grid">
                    <div className="hybrid-step-box">
                      <span className="step-num">1</span>
                      <h4>Agrupamiento Orgánico HDBSCAN</h4>
                      <p>
                        <strong>HDBSCAN</strong> descubre islas naturales por densidad musical y separa las
                        canciones singulares como «polvo estelar» (que puedes absorber opcionalmente hacia
                        la constelación más cercana).
                      </p>
                    </div>
                    <div className="hybrid-step-box">
                      <span className="step-num">2</span>
                      <h4>Geometría 3D Directa sobre UMAP</h4>
                      <p>
                        Las constelaciones se calculan directamente sobre las coordenadas 3D de UMAP para
                        generar territorios limpios y envolventes sin solapamientos visuales.
                      </p>
                    </div>
                    <div className="hybrid-step-box">
                      <span className="step-num">3</span>
                      <h4>Cascos P85 y Líneas MST</h4>
                      <p>
                        Los <strong>cascos convexos</strong> envuelven el núcleo denso (percentil 85) de cada
                        constelación y el <strong>Árbol Generador Mínimo (MST)</strong> traza el esqueleto
                        que conecta sus temas más cercanos.
                      </p>
                    </div>
                    <div className="hybrid-step-box">
                      <span className="step-num">4</span>
                      <h4>Ejes Manuales vs UMAP</h4>
                      <p>
                        ¿Quieres correlacionar variables físicas exactas como <em>BPM vs Brillo vs Dinámica</em>?
                        Cambia en un clic a <strong>Ejes Manuales</strong> y consulta el glosario en la
                        pestaña contigua.
                      </p>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* =========================================================================
              PESTAÑA 3: EJES MANUALES (Glosario de Métricas Principales)
             ========================================================================= */}
          {activeTab === "manual_axes" && (
            <div className="algo-content-section">
              <div className="info-banner-box">
                <SlidersHorizontal size={20} className="info-icon" />
                <div>
                  <strong className="info-banner-title">¿Cómo funciona el modo de Ejes Manuales?</strong>
                  <p>
                    En lugar de dejar que un algoritmo opaco determine las posiciones espaciales, en el
                    modo <strong>Ejes Manuales</strong> eres tú quien asigna directamente una métrica física
                    a cada dimensión del espacio. Es la forma más transparente y científica de correlacionar
                    variables acústicas reales (por ejemplo: BPM vs Brillo en Hz vs Rango Dinámico en dB).
                  </p>
                  <div className="info-banner-flow">
                    <span className="info-flow-chip">
                      <span className="info-flow-chip-label">X</span> Horizontal
                    </span>
                    <span className="info-flow-arrow" aria-hidden="true">·</span>
                    <span className="info-flow-chip">
                      <span className="info-flow-chip-label">Y</span> Vertical
                    </span>
                    <span className="info-flow-arrow" aria-hidden="true">·</span>
                    <span className="info-flow-chip">
                      <span className="info-flow-chip-label">Z</span> Profundidad 3D
                    </span>
                  </div>
                </div>
              </div>

              {/* Presets Tridimensionales Sinérgicos */}
              <div className="modes-summary-box" style={{ marginBottom: "0.85rem" }}>
                <div className="presets-section-header">
                  <div>
                    <h4>Presets y Tríadas Sinérgicas Recomendadas para Ejes 3D:</h4>
                    <span className="presets-section-subtitle">
                      Haz clic en cualquiera de las tríadas recomendadas para proyectar automáticamente la Galaxia 3D en esos ejes:
                    </span>
                  </div>
                  {activePresetId && (
                    <span className="preset-active-indicator-badge">
                      <CheckCircle2 size={13} /> Preset activo sincronizado
                    </span>
                  )}
                </div>

                <div className="hybrid-steps-grid" style={{ marginTop: "0.6rem" }}>
                  {MANUAL_AXES_PRESETS.map((preset) => {
                    const isActive = activePresetId === preset.id;
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        className={`hybrid-step-box hybrid-step-box-interactive ${isActive ? "active-preset-box" : ""}`}
                        onClick={() => {
                          if (onApplyPreset) {
                            onApplyPreset(preset);
                          }
                        }}
                        title={`Proyectar Galaxia 3D con ${preset.name} (X: ${preset.xLabel}, Y: ${preset.yLabel}, Z: ${preset.zLabel})`}
                      >
                        <div className="preset-card-top">
                          <span className="step-num">{preset.letter}</span>
                          {isActive ? (
                            <span className="preset-active-badge">
                              <CheckCircle2 size={12} /> Activo en Ejes
                            </span>
                          ) : (
                            <span className="preset-apply-hint">
                              <Sparkles size={11} /> Clic para Proyectar
                            </span>
                          )}
                        </div>
                        <h4>{preset.name}</h4>
                        <p>
                          <strong>X:</strong> {preset.xLabel} · <strong>Y:</strong> {preset.yLabel} · <strong>Z:</strong> {preset.zLabel}.<br />
                          {preset.description}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Barra de Búsqueda y Filtros de Categoría */}
              <div className="glossary-toolbar">
                <div className="search-input-box">
                  <Search size={16} className="search-icon" />
                  <input
                    type="text"
                    placeholder="Buscar métrica (ej. BPM, estabilidad, compás, brillo, armónico, decibelios, año)..."
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    className="glossary-search"
                  />
                  {searchQuery && (
                    <button
                      type="button"
                      className="btn-clear-search"
                      onClick={() => setSearchQuery("")}
                    >
                      <X size={14} />
                    </button>
                  )}
                </div>

                <div className="category-chips">
                  {[
                    { id: "all", label: "Todas las Métricas" },
                    { id: "metadata", label: "Época y Metadatos" },
                    { id: "rhythm", label: "Ritmo y Compás" },
                    { id: "dynamics", label: "Energía y Dinámica" },
                    { id: "spectrum", label: "Timbre y Espectro" },
                    { id: "harmonic", label: "Armonía y Tonalidad" },
                  ].map((cat) => (
                    <button
                      key={cat.id}
                      type="button"
                      className={`cat-chip ${selectedCategory === cat.id ? "active" : ""}`}
                      onClick={() => setSelectedCategory(cat.id)}
                    >
                      {cat.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Grid de Métricas */}
              <div className="glossary-grid">
                {filteredMetrics.map((metric) => {
                  const isHighlighted = highlightMetric === metric.key;
                  return (
                    <div
                      key={metric.key}
                      className={`glossary-card ${isHighlighted ? "highlighted-card" : ""}`}
                    >
                      <div className="glossary-card-header">
                        <div className="metric-header-top">
                          <span className="metric-key-code">#{metric.key}</span>
                          <span className="metric-unit-badge">{metric.unit}</span>
                        </div>
                        <h4>{metric.name}</h4>
                      </div>

                      <div className="glossary-card-body">
                        <div className="glossary-desc-item">
                          <strong className="text-cyan">¿Qué representa musicalmente?</strong>
                          <p>{metric.musicalMeaning}</p>
                        </div>

                        <div className="glossary-desc-item">
                          <strong className="text-muted">Cálculo acústico / físico:</strong>
                          <p className="formula-text">{metric.formulaDescription}</p>
                        </div>

                        <div className="values-range-row">
                          <div className="range-box low-range">
                            <span className="range-tag">Valores Bajos:</span>
                            <p>{metric.lowValueMeaning}</p>
                          </div>
                          <div className="range-box high-range">
                            <span className="range-tag">Valores Altos:</span>
                            <p>{metric.highValueMeaning}</p>
                          </div>
                        </div>

                        <div className="metric-typical-range">
                          <span>Rango típico en librerías:</span> <strong>{metric.typicalRange}</strong>
                        </div>
                      </div>
                    </div>
                  );
                })}

                {filteredMetrics.length === 0 && (
                  <div className="no-results-box">
                    <p>No se encontraron métricas para los criterios seleccionados.</p>
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => {
                        setSearchQuery("");
                        setSelectedCategory("all");
                      }}
                    >
                      Restablecer filtros
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Pie del Modal con Acceso Rápido */}
        <div className="algo-modal-footer">
          <div className="footer-tip">
            <Sparkles size={14} className="accent-icon" />
            <span>
              Tip: Puedes pulsar <strong>Esc</strong> en cualquier momento para volver al mapa 3D.
            </span>
          </div>
          <button type="button" className="btn-primary" onClick={onClose}>
            Entendido, volver al Mapa
          </button>
        </div>
      </div>
    </div>
  );
};
