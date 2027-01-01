import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Compass, Search, Sparkles } from "lucide-react";
import {
  AlgorithmType,
  CANONICAL_LYRIC_THEMES,
  CameraProjectionType,
  ColormapName,
  ConstellationClusterSummary,
  ConstellationResponse,
  ScalingType,
  SphereFilterMode,
  TrackSummaryNode,
} from "../../types";
import { getColormapCssGradient, sampleColormap } from "../../utils/colormaps";
import { CANONICAL_MACRO_GENRES } from "../../utils/macroGenres";
import { computeAxisRange, computeColorRange, formatMetricValue, getMetricLabel, scaleMetricArray } from "../../utils/scaling";
import { getUiPreferences, updateUiPreference } from "../../utils/uiPreferences";

interface PointCloudCanvasProps {
  nodes: TrackSummaryNode[];
  dimensions: 2 | 3;
  algorithm?: AlgorithmType;
  axisX?: string;
  axisY?: string;
  axisZ?: string;
  cameraProjection?: CameraProjectionType;
  onToggleCameraProjection?: (mode: CameraProjectionType) => void;
  colorMetric: string;
  colormap: ColormapName;
  scaling: ScalingType;
  colorScaling?: ScalingType;
  pointSize: number;
  selectedTrackId: number | null;
  onSelectTrack: (node: TrackSummaryNode) => void;

  // Esfera de proximidad y aislamiento SAA
  sphereActive?: boolean;
  sphereMode?: SphereFilterMode;
  sphereRadius?: number;
  acousticThreshold?: number;
  acousticDistances?: Float32Array | null;
  onToggleSphere?: () => void;
  onChangeSphereMode?: (mode: SphereFilterMode) => void;
  onChangeSphereRadius?: (r: number) => void;
  onChangeAcousticThreshold?: (t: number) => void;
  locateTargetNode?: TrackSummaryNode | null;

  // Aislamiento y navegación desde el Buscador de Canciones
  searchFilterActive?: boolean;
  searchMatchingIds?: Set<number> | null;
  searchHideNonMatches?: boolean;
  onOpenSearch?: () => void;

  // ROADMAP-002: Constelaciones Sonoras (HDBSCAN / K-Means)
  constellationsEnabled?: boolean;
  constellationData?: ConstellationResponse | null;
  colorByConstellation?: boolean;
  showConstellationHulls?: boolean;
  showConstellationMst?: boolean;
  showConstellationLabels?: boolean;
  constellationLabelsHoverOnly?: boolean;
  hoveredConstellationId?: number | null;
  onHoverConstellation?: (clusterId: number | null) => void;
  activeConstellationId?: number | null;
  flyTargetConstellation?: ConstellationClusterSummary | null;
  isConstellationPanelOpen?: boolean;
  onToggleConstellationPanel?: () => void;
  constellationPanelNode?: React.ReactNode;

  // Coloración y filtrado por Macro-Tema Lírico IA
  colorByLyricTheme?: boolean;
  lyricThemeFilterId?: number | null;

  // Coloración y filtrado por Macro-Género IA (2 niveles)
  colorByMacroGenre?: boolean;
  macroGenreFilterId?: number | null;

  // TASK-017: Escalado de tamaño de estrellas por reproducciones Last.fm
  sizeByPlaycount?: boolean;
  playcountSizeRange?: { min: number; max: number } | null;
}

/**
 * Generador de etiquetas tipográficas flotantes en WebGL (Billboard Sprites con CanvasTexture 2D)
 * para renderizar marcas numéricas y títulos de ejes siempre orientados hacia la cámara.
 */
function createTextSprite(
  text: string,
  options: {
    fontSize?: number;
    color?: string;
    bgColor?: string;
    borderColor?: string;
    paddingX?: number;
    paddingY?: number;
    scaleMultiplier?: number;
  } = {}
): THREE.Sprite {
  const {
    fontSize = 24,
    color = "#ffffff",
    bgColor = "rgba(9, 14, 26, 0.90)",
    borderColor = "rgba(71, 85, 105, 0.7)",
    paddingX = 10,
    paddingY = 6,
    scaleMultiplier = 1.0,
  } = options;

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return new THREE.Sprite();

  ctx.font = `600 ${fontSize}px Inter, -apple-system, sans-serif`;
  const metrics = ctx.measureText(text);
  const textWidth = Math.ceil(metrics.width);
  const textHeight = Math.ceil(fontSize * 1.25);

  const w = textWidth + paddingX * 2;
  const h = textHeight + paddingY * 2;

  // Canvas en 2x para nitidez retiniana en monitores 4K y HiDPI
  canvas.width = Math.max(32, w * 2);
  canvas.height = Math.max(32, h * 2);
  ctx.scale(2, 2);

  // Fondo redondeado elegante (pill)
  const r = 6;
  ctx.beginPath();
  ctx.moveTo(r, 0);
  ctx.lineTo(w - r, 0);
  ctx.quadraticCurveTo(w, 0, w, r);
  ctx.lineTo(w, h - r);
  ctx.quadraticCurveTo(w, h, w - r, h);
  ctx.lineTo(r, h);
  ctx.quadraticCurveTo(0, h, 0, h - r);
  ctx.lineTo(0, r);
  ctx.quadraticCurveTo(0, 0, r, 0);
  ctx.closePath();

  if (bgColor) {
    ctx.fillStyle = bgColor;
    ctx.fill();
  }
  if (borderColor) {
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  ctx.fillStyle = color;
  ctx.font = `600 ${fontSize}px Inter, -apple-system, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, w / 2, h / 2 + 1);

  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;

  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthTest: false,
    depthWrite: false,
  });

  const sprite = new THREE.Sprite(material);
  const aspect = w / h;
  const baseH = (fontSize <= 24 ? 2.6 : 3.4) * scaleMultiplier;
  sprite.scale.set(baseH * aspect, baseH, 1);
  return sprite;
}

/**
 * Crea una geometría circular cerrada de radio r en el plano XY (Z = 0)
 */
function createCircleGeometry(radius = 1, segments = 64): THREE.BufferGeometry {
  const points: THREE.Vector3[] = [];
  for (let i = 0; i <= segments; i++) {
    const theta = (i / segments) * Math.PI * 2;
    points.push(new THREE.Vector3(Math.cos(theta) * radius, Math.sin(theta) * radius, 0));
  }
  return new THREE.BufferGeometry().setFromPoints(points);
}

const VERTEX_SHADER = `
  attribute float size;
  attribute vec3 customColor;
  attribute float isSelected;
  attribute float acousticDist;
  attribute float isSearchMatch;
  attribute float isConstellationTrack;

  uniform float uOrthoZoom;
  uniform vec3 uSphereCenter;
  uniform float uSphereRadius;
  uniform float uAcousticThreshold;
  uniform int uFilterMode; // 0: off, 1: visual 3D, 2: acoustic SAA, 3: search filter
  uniform int uFilterHideNonMatches; // 0: atenuar a gris tenue, 1: ocultar totalmente
  uniform int uConstellationsEnabled;

  varying vec3 vColor;
  varying float vSelected;
  varying float vFilteredOut;
  varying float vIsConstellationNoise;

  void main() {
    vec3 baseCol = length(customColor) > 0.001 ? customColor : vec3(0.25, 0.65, 0.95);
    vSelected = isSelected;

    float filteredOut = 0.0;
    if (uFilterMode == 1) {
      // Modo Visual: distancia euclídea 3D a la esfera
      float d = distance(position, uSphereCenter);
      if (d > uSphereRadius && isSelected < 0.5) {
        filteredOut = 1.0;
      }
    } else if (uFilterMode == 2) {
      // Modo SAA: distancia sónica multidimensional
      if (acousticDist > uAcousticThreshold && isSelected < 0.5) {
        filteredOut = 1.0;
      }
    } else if (uFilterMode == 3) {
      // Modo Búsqueda: filtrar los puntos que no coinciden con la búsqueda activa
      if (isSearchMatch < 0.5 && isSelected < 0.5) {
        filteredOut = 1.0;
      }
    }

    vFilteredOut = filteredOut;

    float isNoise = 0.0;
    if (uConstellationsEnabled == 1 && isConstellationTrack < 0.5 && isSelected < 0.5) {
      isNoise = 1.0;
    }
    vIsConstellationNoise = isNoise;

    if (filteredOut > 0.5) {
      // Convertir a escala de grises atenuada para los puntos fuera de la esfera/filtro
      float luma = dot(baseCol, vec3(0.299, 0.587, 0.114));
      vColor = vec3(luma * 0.25);
    } else {
      vColor = baseCol;
    }

    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    float baseSize = size > 0.0 ? size : 3.6;
    if (filteredOut > 0.5) {
      if (uFilterHideNonMatches == 1) {
        baseSize = 0.0;
      } else {
        baseSize *= 0.55;
      }
    } else if (isNoise > 0.5) {
      baseSize *= 0.60;
    } else if (uFilterMode == 3 && isSearchMatch > 0.5) {
      baseSize *= 1.35;
    }

    float pointSz;
    if (isOrthographic) {
      // Modo ortográfico: escala paralela pura, sin distorsión por profundidad Z
      float zoomFactor = clamp(sqrt(max(0.1, uOrthoZoom)), 0.6, 3.2);
      pointSz = baseSize * 2.5 * zoomFactor * (1.0 + isSelected * 1.4);
    } else {
      // Modo perspectiva: atenuación focal clásica según la distancia euclídea al plano de cámara
      float distScale = 290.0 / max(15.0, -mvPosition.z);
      pointSz = baseSize * distScale * (1.0 + isSelected * 1.4);
    }

    gl_PointSize = clamp(pointSz, 0.0, 64.0);
    gl_Position = projectionMatrix * mvPosition;

    // Prioridad visual en el buffer de profundidad para evitar que puntos atenuados ensombrezcan al seleccionado/coincidente
    if (isSelected > 0.5) {
      gl_Position.z -= 0.005;
    } else if (uFilterMode == 3 && isSearchMatch > 0.5) {
      gl_Position.z -= 0.002;
    } else if (uConstellationsEnabled == 1) {
      if (isNoise > 0.5) {
        gl_Position.z += 0.003;
      } else {
        gl_Position.z -= 0.002;
      }
    }
  }
`;

const FRAGMENT_SHADER = `
  uniform int uFilterHideNonMatches;

  varying vec3 vColor;
  varying float vSelected;
  varying float vFilteredOut;
  varying float vIsConstellationNoise;

  void main() {
    if (vFilteredOut > 0.5 && uFilterHideNonMatches == 1) {
      discard;
    }

    vec2 uv = gl_PointCoord.xy - vec2(0.5);
    float r = length(uv);
    if (r > 0.5) discard;

    // Difuminado equilibrado en los bordes (punto medio entre nitidez y suavidad):
    // Núcleo sólido bien definido (hasta r = 0.21) con desvanecimiento suave hacia el perímetro (0.49)
    float alpha = 1.0 - smoothstep(0.21, 0.49, r);
    if (vFilteredOut > 0.5) {
      alpha *= 0.08;
    } else if (vIsConstellationNoise > 0.5) {
      alpha *= 0.30;
    }

    vec3 finalColor = vColor;
    if (vSelected > 0.5) {
      float ring = smoothstep(0.24, 0.35, r) * (1.0 - smoothstep(0.37, 0.49, r));
      finalColor = mix(vColor * 1.35, vec3(1.0, 1.0, 1.0), ring * 0.95);
      alpha = max(alpha, ring);
    }

    if (alpha < 0.005) discard;

    gl_FragColor = vec4(finalColor, alpha);
  }
`;

export const PointCloudCanvas: React.FC<PointCloudCanvasProps> = React.memo(({
  nodes,
  dimensions,
  algorithm = "pca",
  axisX = "bpm",
  axisY = "spectral_centroid_mean",
  axisZ = "lufs_integrated_approx",
  cameraProjection = "perspective",
  onToggleCameraProjection,
  colorMetric,
  colormap,
  scaling,
  colorScaling,
  pointSize,
  selectedTrackId,
  onSelectTrack,
  sphereActive = false,
  sphereMode = "visual",
  sphereRadius = 18.0,
  acousticThreshold = 0.35,
  acousticDistances = null,
  onToggleSphere,
  onChangeSphereMode,
  onChangeSphereRadius,
  onChangeAcousticThreshold,
  locateTargetNode = null,
  searchFilterActive = false,
  searchMatchingIds = null,
  searchHideNonMatches = false,
  onOpenSearch,
  constellationsEnabled = false,
  constellationData = null,
  colorByConstellation = true,
  showConstellationHulls = true,
  showConstellationMst = true,
  showConstellationLabels = true,
  constellationLabelsHoverOnly = true,
  hoveredConstellationId = null,
  onHoverConstellation,
  activeConstellationId = null,
  flyTargetConstellation = null,
  isConstellationPanelOpen = false,
  onToggleConstellationPanel,
  constellationPanelNode,
  colorByLyricTheme = false,
  lyricThemeFilterId = null,
  colorByMacroGenre = false,
  macroGenreFilterId = null,
  sizeByPlaycount = false,
  playcountSizeRange = null,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const perspCameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const orthoCameraRef = useRef<THREE.OrthographicCamera | null>(null);
  const activeCameraRef = useRef<THREE.PerspectiveCamera | THREE.OrthographicCamera | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const pointsRef = useRef<THREE.Points | null>(null);
  const materialRef = useRef<THREE.ShaderMaterial | null>(null);
  const gridHelperRef = useRef<THREE.GridHelper | null>(null);
  const graduatedAxesGroupRef = useRef<THREE.Group | null>(null);
  const constellationsGroupRef = useRef<THREE.Group | null>(null);
  const sphereMeshRef = useRef<THREE.Mesh | null>(null);
  const sphereWireframeRef = useRef<THREE.Group | null>(null);
  const sphereWireMatRef = useRef<THREE.LineBasicMaterial | null>(null);
  const nodesRef = useRef<TrackSummaryNode[]>(nodes);
  nodesRef.current = nodes;

  // Búferes e historial para ordenación por profundidad en caliente (Back-to-Front Depth Sorting)
  const sortIndicesRef = useRef<Uint32Array | null>(null);
  const sortDistancesRef = useRef<Float32Array | null>(null);
  const lastSortCamPosRef = useRef<THREE.Vector3>(new THREE.Vector3(Infinity, Infinity, Infinity));
  const lastSortCamTargetRef = useRef<THREE.Vector3>(new THREE.Vector3(Infinity, Infinity, Infinity));
  const lastSortTimeRef = useRef<number>(0);
  const tempDirRef = useRef<THREE.Vector3>(new THREE.Vector3());

  // Estado del panel flotante de rangos de ejes (persistente y ocultable)
  const [showAxisRangesHud, setShowAxisRangesHud] = useState<boolean>(
    () => getUiPreferences().showAxisHud
  );

  useEffect(() => {
    updateUiPreference("showAxisHud", showAxisRangesHud);
  }, [showAxisRangesHud]);

  // Posición de los ejes graduados en la escena: "border" (en el marco exterior) o "center" (en el origen 0,0,0)
  const [axesPosition, setAxesPosition] = useState<"border" | "center">(
    () => getUiPreferences().axesPosition
  );

  useEffect(() => {
    updateUiPreference("axesPosition", axesPosition);
  }, [axesPosition]);

  // Rangos numéricos calculados para cada eje
  const rangeX = useMemo(
    () => computeAxisRange("x", axisX, algorithm, scaling, nodes),
    [axisX, algorithm, scaling, nodes]
  );
  const rangeY = useMemo(
    () => computeAxisRange("y", axisY, algorithm, scaling, nodes),
    [axisY, algorithm, scaling, nodes]
  );
  const rangeZ = useMemo(
    () => computeAxisRange("z", axisZ, algorithm, scaling, nodes),
    [axisZ, algorithm, scaling, nodes]
  );
  const effectiveColorScaling = colorScaling ?? scaling;
  const resolvedColorMetric = useMemo(() => {
    const firstMetrics = nodes[0]?.metrics;
    if (!firstMetrics || firstMetrics[colorMetric] !== undefined) return colorMetric;
    if (firstMetrics[`${colorMetric}_mean`] !== undefined) return `${colorMetric}_mean`;
    const candidate = Object.keys(firstMetrics).find(
      (k) => k === colorMetric || k.startsWith(`${colorMetric}_`)
    );
    return candidate || colorMetric;
  }, [nodes, colorMetric]);

  const range4 = useMemo(
    () => computeColorRange(resolvedColorMetric, effectiveColorScaling, nodes),
    [resolvedColorMetric, effectiveColorScaling, nodes]
  );

  // Sincronización en caliente para los manejadores de eventos del ratón (Raycaster)
  const sphereActiveRef = useRef<boolean>(sphereActive);
  sphereActiveRef.current = sphereActive;
  const sphereModeRef = useRef<SphereFilterMode>(sphereMode);
  sphereModeRef.current = sphereMode;
  const sphereRadiusRef = useRef<number>(sphereRadius);
  sphereRadiusRef.current = sphereRadius;
  const acousticThresholdRef = useRef<number>(acousticThreshold);
  acousticThresholdRef.current = acousticThreshold;
  const selectedTrackIdRef = useRef<number | null>(selectedTrackId);
  selectedTrackIdRef.current = selectedTrackId;
  const acousticDistancesRef = useRef<Float32Array | null>(acousticDistances);
  acousticDistancesRef.current = acousticDistances;
  const searchFilterActiveRef = useRef<boolean>(searchFilterActive);
  searchFilterActiveRef.current = searchFilterActive;
  const searchMatchingIdsRef = useRef<Set<number> | null>(searchMatchingIds);
  searchMatchingIdsRef.current = searchMatchingIds;
  const constellationsEnabledRef = useRef<boolean>(constellationsEnabled);
  constellationsEnabledRef.current = constellationsEnabled;
  const activeConstellationIdRef = useRef<number | null>(activeConstellationId);
  activeConstellationIdRef.current = activeConstellationId;
  const constellationNodeIdsRef = useRef<number[] | null>(
    constellationData ? constellationData.node_cluster_ids : null
  );
  constellationNodeIdsRef.current = constellationData ? constellationData.node_cluster_ids : null;
  const constellationLabelsHoverOnlyRef = useRef<boolean>(constellationLabelsHoverOnly);
  constellationLabelsHoverOnlyRef.current = constellationLabelsHoverOnly;
  const externalHoveredConstellationIdRef = useRef<number | null>(hoveredConstellationId);
  externalHoveredConstellationIdRef.current = hoveredConstellationId;
  const constellationHullMeshesRef = useRef<THREE.Mesh[]>([]);
  const constellationLabelSpritesRef = useRef<THREE.Sprite[]>([]);
  const hoveredConstellationIdInternalRef = useRef<number | null>(null);
  const dimensionsRef = useRef<2 | 3>(dimensions);
  dimensionsRef.current = dimensions;

  // Búferes reutilizables en RAM/VRAM para interpolación suave (morphing a 120 FPS) entre proyecciones
  const currentPosRef = useRef<Float32Array | null>(null);
  const startPosRef = useRef<Float32Array | null>(null);
  const targetPosRef = useRef<Float32Array | null>(null);
  const morphStartTimeRef = useRef<number>(0);
  const isMorphingRef = useRef<boolean>(false);
  const lastLayoutKeyRef = useRef<string>("");

  const cameraProjectionRef = useRef<CameraProjectionType>(cameraProjection);
  cameraProjectionRef.current = cameraProjection;

  const uniformsRef = useRef<{
    uOrthoZoom: { value: number };
    uSphereCenter: { value: THREE.Vector3 };
    uSphereRadius: { value: number };
    uAcousticThreshold: { value: number };
    uFilterMode: { value: number };
    uFilterHideNonMatches: { value: number };
    uConstellationsEnabled: { value: number };
  }>({
    uOrthoZoom: { value: 1.0 },
    uSphereCenter: { value: new THREE.Vector3(0, 0, 0) },
    uSphereRadius: { value: 18.0 },
    uAcousticThreshold: { value: 0.35 },
    uFilterMode: { value: 0 },
    uFilterHideNonMatches: { value: 0 },
    uConstellationsEnabled: { value: 0 },
  });

  const flyAnimRef = useRef<{
    startTarget: THREE.Vector3;
    endTarget: THREE.Vector3;
    startCamPos: THREE.Vector3;
    endCamPos: THREE.Vector3;
    startZoom?: number;
    endZoom?: number;
    startTime: number;
    duration: number;
  } | null>(null);

  const flyToNodeRef = useRef<((node: TrackSummaryNode, zoomIn?: boolean) => void) | null>(null);

  const [hoveredNode, setHoveredNode] = useState<TrackSummaryNode | null>(null);
  const [fps, setFps] = useState<number>(120);

  // Inicialización del motor WebGL / Three.js
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x070a12);
    sceneRef.current = scene;

    // Rejilla de referencia sutil en el espacio 3D
    const gridHelper = new THREE.GridHelper(100, 20, 0x1e293b, 0x0f172a);
    gridHelper.position.y = -48;
    gridHelper.visible = dimensions === 3;
    scene.add(gridHelper);
    gridHelperRef.current = gridHelper;

    // Grupo de Ejes Graduados con Marcas y Números (2D / 3D)
    const graduatedAxesGroup = new THREE.Group();
    scene.add(graduatedAxesGroup);
    graduatedAxesGroupRef.current = graduatedAxesGroup;

    // Grupo 3D para Constelaciones Sonoras (Hulls translúcidos, esqueletos MST y etiquetas 3D)
    const constellationsGroup = new THREE.Group();
    scene.add(constellationsGroup);
    constellationsGroupRef.current = constellationsGroup;

    const aspect = container.clientWidth / Math.max(1, container.clientHeight);

    // Cámara de Perspectiva (con punto de fuga y sensación de profundidad)
    const perspCamera = new THREE.PerspectiveCamera(55, aspect, 0.1, 1000);
    perspCamera.position.set(0, 18, 105);
    perspCameraRef.current = perspCamera;

    // Cámara Ortográfica (proyección paralela sin deformación métrica / isométrica)
    const frustumHeight = 110;
    const orthoCamera = new THREE.OrthographicCamera(
      (-frustumHeight * aspect) / 2,
      (frustumHeight * aspect) / 2,
      frustumHeight / 2,
      -frustumHeight / 2,
      -1000,
      1000
    );
    orthoCamera.position.set(0, 18, 105);
    orthoCameraRef.current = orthoCamera;

    const initialCamera = cameraProjectionRef.current === "orthographic" ? orthoCamera : perspCamera;
    activeCameraRef.current = initialCamera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
    });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = "";
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const controls = new OrbitControls(initialCamera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.rotateSpeed = 0.75;
    controls.zoomSpeed = 1.1;
    if (cameraProjectionRef.current === "orthographic") {
      controls.minZoom = 0.15;
      controls.maxZoom = 25.0;
    } else {
      controls.maxDistance = 300;
      controls.minDistance = 5;
    }
    controlsRef.current = controls;

    // Geometría única en VRAM para 30.000+ puntos (1 sola llamada de dibujado a la GPU)
    const geometry = new THREE.BufferGeometry();
    const material = new THREE.ShaderMaterial({
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      uniforms: uniformsRef.current,
      transparent: true,
      depthTest: true,
      depthWrite: false, // Depth write desactivado para permitir fusión continua de bordes difuminados
      blending: THREE.NormalBlending,
    });
    materialRef.current = material;

    const points = new THREE.Points(geometry, material);
    points.frustumCulled = false;
    points.renderOrder = 2; // Prioridad visual superior: los puntos se proyectan por encima de la esfera y los anillos
    scene.add(points);
    pointsRef.current = points;

    // Mallas de la Esfera 3D de Aislamiento (Aura translúcida ultra-sutil + Anillos Ortogonales estilo Giroscopio)
    const sphereGeom = new THREE.SphereGeometry(1, 32, 24);
    const sphereMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.035, // Volumen sutil sin generar neblina que oculte los puntos
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const sphereMesh = new THREE.Mesh(sphereGeom, sphereMat);
    sphereMesh.renderOrder = 1; // Se dibuja antes que los puntos
    sphereMesh.visible = false;
    scene.add(sphereMesh);
    sphereMeshRef.current = sphereMesh;

    // Anillos ortogonales en los 3 ejes (XY, XZ, YZ) estilo giroscopio 3D limpio
    const ringXYGeom = createCircleGeometry(1, 64);
    const ringXZGeom = createCircleGeometry(1, 64);
    ringXZGeom.rotateX(Math.PI / 2);
    const ringYZGeom = createCircleGeometry(1, 64);
    ringYZGeom.rotateY(Math.PI / 2);

    const wireMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.45,
      depthWrite: false,
    });
    sphereWireMatRef.current = wireMat;

    const ringXY = new THREE.LineLoop(ringXYGeom, wireMat);
    const ringXZ = new THREE.LineLoop(ringXZGeom, wireMat);
    const ringYZ = new THREE.LineLoop(ringYZGeom, wireMat);

    ringXY.renderOrder = 1;
    ringXZ.renderOrder = 1;
    ringYZ.renderOrder = 1;

    const wireGroup = new THREE.Group();
    wireGroup.renderOrder = 1;
    wireGroup.add(ringXY, ringXZ, ringYZ);
    wireGroup.visible = false;
    scene.add(wireGroup);
    sphereWireframeRef.current = wireGroup;

    // Raycaster para selección e inspección instantánea
    const raycaster = new THREE.Raycaster();
    raycaster.params.Points.threshold = 1.15;
    const mouse = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };
    let activePointerId: number | null = null;
    let isPointerDown = false;
    let lastRaycastTime = 0;

    const updateMouseCoords = (ev: MouseEvent | PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    };

    const isCandidateSelectable = (cand: TrackSummaryNode, idx: number): boolean => {
      // 1. Si la esfera de proximidad está activa
      if (sphereActiveRef.current && selectedTrackIdRef.current !== null) {
        const selNode = nodesRef.current.find((n) => n.id === selectedTrackIdRef.current);
        if (selNode && cand.id !== selNode.id) {
          if (sphereModeRef.current === "visual") {
            const dx = cand.x - selNode.x;
            const dy = cand.y - selNode.y;
            const dz = dimensionsRef.current === 2 ? 0 : cand.z - selNode.z;
            const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (dist > sphereRadiusRef.current) return false;
          } else if (sphereModeRef.current === "acoustic") {
            const acDists = acousticDistancesRef.current;
            if (acDists && idx < acDists.length && acDists[idx] > acousticThresholdRef.current) {
              return false;
            }
          }
        }
      }

      // 2. Si el aislamiento de búsqueda está activo
      if (
        searchFilterActiveRef.current &&
        searchMatchingIdsRef.current &&
        searchMatchingIdsRef.current.size > 0
      ) {
        if (!searchMatchingIdsRef.current.has(cand.id)) {
          return false;
        }
      }

      // 3. Si las constelaciones están activas
      if (
        constellationsEnabledRef.current &&
        constellationNodeIdsRef.current &&
        idx < constellationNodeIdsRef.current.length
      ) {
        if (activeConstellationIdRef.current !== null) {
          if (constellationNodeIdsRef.current[idx] !== activeConstellationIdRef.current) {
            return false;
          }
        } else {
          if (constellationNodeIdsRef.current[idx] < 0) {
            return false;
          }
        }
      }

      return true;
    };

    const findBestIntersectionNode = (intersects: THREE.Intersection[]): TrackSummaryNode | null => {
      if (!intersects || intersects.length === 0) return null;

      // Filtrar únicamente los nodos seleccionables (omitiendo puntos atenuados o fuera del filtro)
      const validHits: Array<{ hit: THREE.Intersection; node: TrackSummaryNode }> = [];
      for (let i = 0; i < intersects.length; i++) {
        const h = intersects[i];
        if (h.index === undefined) continue;
        const n = nodesRef.current[h.index];
        if (n && isCandidateSelectable(n, h.index)) {
          validHits.push({ hit: h, node: n });
        }
      }

      if (validHits.length === 0) return null;
      if (validHits.length === 1) return validHits[0].node;

      // Si hay varios candidatos seleccionables a lo largo del rayo, tomar el más cercano a la cámara,
      // o el más centrado bajo el cursor si están en una profundidad visual muy cercana (< 3.5 unidades)
      const first = validHits[0];
      let best = first;
      let minRayDist = first.hit.distanceToRay ?? 999;

      for (let i = 1; i < validHits.length; i++) {
        const item = validHits[i];
        const depthDiff = item.hit.distance - first.hit.distance;
        if (depthDiff < 3.5) {
          const rayD = item.hit.distanceToRay ?? 999;
          if (rayD < minRayDist * 0.7) {
            best = item;
            minRayDist = rayD;
          }
        }
      }

      return best.node;
    };

    /**
     * Vuelo suave de cámara (Fly-To) para centrarse en un nodo y acercar la vista
     */
    const flyToNode = (node: TrackSummaryNode, zoomIn: boolean = true) => {
      const controls = controlsRef.current;
      const activeCam = activeCameraRef.current;
      if (!controls || !activeCam) return;

      const targetPos = new THREE.Vector3(
        node.x,
        node.y,
        dimensionsRef.current === 2 ? 0 : node.z
      );

      const startTarget = controls.target.clone();
      const startCamPos = activeCam.position.clone();
      const camOffset = new THREE.Vector3().subVectors(startCamPos, startTarget);

      let currentDist = camOffset.length();
      if (currentDist < 0.001) {
        camOffset.set(0, 0, 30);
        currentDist = 30;
      }

      // Queremos que se centre en el nodo y haga zoom in (como al aislar o localizar)
      let targetDist: number;
      if (zoomIn) {
        if (currentDist > 45.0) {
          targetDist = 26.0; // Zoom in desde lejos
        } else if (currentDist > 22.0) {
          targetDist = Math.max(16.0, currentDist * 0.65); // 35% más cerca
        } else {
          targetDist = Math.max(12.0, currentDist * 0.8); // 20% más cerca si ya está cerca
        }
      } else {
        targetDist = Math.max(15.0, Math.min(currentDist, 55.0));
      }

      camOffset.normalize().multiplyScalar(targetDist);
      const endCamPos = new THREE.Vector3().addVectors(targetPos, camOffset);

      let startZoom: number | undefined;
      let endZoom: number | undefined;
      if (activeCam instanceof THREE.OrthographicCamera) {
        startZoom = activeCam.zoom || 1.0;
        endZoom = zoomIn ? Math.min(8.0, startZoom * 1.45) : startZoom;
      }

      flyAnimRef.current = {
        startTarget,
        endTarget: targetPos,
        startCamPos,
        endCamPos,
        startZoom,
        endZoom,
        startTime: performance.now(),
        duration: 420,
      };
    };

    flyToNodeRef.current = flyToNode;

    const handlePointerMove = (ev: PointerEvent) => {
      if (ev.pointerType === "touch") return;
      if (isPointerDown || isMorphingRef.current) return;
      const now = performance.now();
      if (now - lastRaycastTime < 16) return;
      lastRaycastTime = now;

      if (!pointsRef.current || nodesRef.current.length === 0) return;
      const activeCam = activeCameraRef.current;
      const controls = controlsRef.current;
      if (!activeCam || !controls) return;

      updateMouseCoords(ev);
      if (activeCam instanceof THREE.OrthographicCamera) {
        const zoom = activeCam.zoom || 1.0;
        raycaster.params.Points.threshold = Math.max(0.4, 1.25 / zoom);
      } else {
        const camDist = activeCam.position.distanceTo(controls.target);
        raycaster.params.Points.threshold = Math.max(1.15, Math.min(3.2, camDist * 0.035 * pointSize));
      }

      raycaster.setFromCamera(mouse, activeCam);
      const intersects = raycaster.intersectObject(pointsRef.current);
      const candidate = findBestIntersectionNode(intersects);

      let detectedClusterId: number | null = null;

      if (candidate) {
        setHoveredNode(candidate);
        renderer.domElement.style.cursor = "pointer";

        const cIdx = nodesRef.current.indexOf(candidate);
        if (
          cIdx >= 0 &&
          constellationNodeIdsRef.current &&
          cIdx < constellationNodeIdsRef.current.length
        ) {
          const cId = constellationNodeIdsRef.current[cIdx];
          if (cId >= 0) {
            detectedClusterId = cId;
          }
        }
      } else {
        setHoveredNode(null);
        renderer.domElement.style.cursor = "grab";
      }

      // Si no tocó un nodo de canción y estamos en vista panorámica (no aislada), comprobar si el cursor está sobre la envolvente o la etiqueta
      if (detectedClusterId === null && constellationsEnabledRef.current && activeConstellationIdRef.current === null) {
        if (constellationHullMeshesRef.current.length > 0) {
          const hullHits = raycaster.intersectObjects(constellationHullMeshesRef.current, false);
          if (hullHits.length > 0 && hullHits[0].object.userData.clusterId !== undefined) {
            detectedClusterId = hullHits[0].object.userData.clusterId;
          }
        }
        if (detectedClusterId === null && constellationLabelSpritesRef.current.length > 0) {
          const spriteHits = raycaster.intersectObjects(constellationLabelSpritesRef.current, false);
          if (spriteHits.length > 0 && spriteHits[0].object.userData.clusterId !== undefined) {
            detectedClusterId = spriteHits[0].object.userData.clusterId;
          }
        }
      }

      if (hoveredConstellationIdInternalRef.current !== detectedClusterId) {
        hoveredConstellationIdInternalRef.current = detectedClusterId;
        onHoverConstellation?.(detectedClusterId);
      }
    };

    const handlePointerDown = (ev: PointerEvent) => {
      if (!ev.isPrimary) {
        // Segundo dedo (pinch-to-zoom): cancelar selección táctil
        isPointerDown = false;
        activePointerId = null;
        return;
      }
      isPointerDown = true;
      activePointerId = ev.pointerId;
      pointerDownPos = { x: ev.clientX, y: ev.clientY };
    };

    const handlePointerCancel = () => {
      isPointerDown = false;
      activePointerId = null;
    };

    let lastClickTime = 0;
    let lastClickedId: number | null = null;

    const handlePointerUp = (ev: PointerEvent) => {
      if (!ev.isPrimary || (activePointerId !== null && ev.pointerId !== activePointerId)) {
        return;
      }
      isPointerDown = false;
      activePointerId = null;
      const isTouch = ev.pointerType === "touch";
      const moveTol = isTouch ? 10 : 5;
      const dx = Math.abs(ev.clientX - pointerDownPos.x);
      const dy = Math.abs(ev.clientY - pointerDownPos.y);
      if (dx > moveTol || dy > moveTol) return; // Fue un arrastre de cámara, no un clic/tap

      if (!pointsRef.current || nodesRef.current.length === 0) return;
      const activeCam = activeCameraRef.current;
      const controls = controlsRef.current;
      if (!activeCam || !controls) return;

      updateMouseCoords(ev);
      const touchBoost = isTouch ? 1.45 : 1.0;
      if (activeCam instanceof THREE.OrthographicCamera) {
        const zoom = activeCam.zoom || 1.0;
        raycaster.params.Points.threshold = Math.max(0.4, 1.25 / zoom) * touchBoost;
      } else {
        const camDist = activeCam.position.distanceTo(controls.target);
        raycaster.params.Points.threshold =
          Math.max(1.15, Math.min(3.2, camDist * 0.035 * pointSize)) * touchBoost;
      }

      raycaster.setFromCamera(mouse, activeCam);
      const intersects = raycaster.intersectObject(pointsRef.current);
      const clicked = findBestIntersectionNode(intersects);

      if (clicked) {
        const now = performance.now();
        const timeDiff = now - lastClickTime;
        const isQuickDoubleClick = timeDiff > 40 && timeDiff < 420 && lastClickedId === clicked.id;

        lastClickTime = now;
        lastClickedId = clicked.id;

        onSelectTrack(clicked);

        if (isQuickDoubleClick) {
          // Doble clic rápido en el mismo círculo: centrar cámara y hacer zoom in
          flyToNode(clicked, true);
        }
      }
    };

    const handleDoubleClick = (ev: MouseEvent) => {
      if (!pointsRef.current || nodesRef.current.length === 0) return;
      const activeCam = activeCameraRef.current;
      const controls = controlsRef.current;
      if (!activeCam || !controls) return;

      updateMouseCoords(ev);
      if (activeCam instanceof THREE.OrthographicCamera) {
        const zoom = activeCam.zoom || 1.0;
        raycaster.params.Points.threshold = Math.max(0.4, 1.25 / zoom);
      } else {
        const camDist = activeCam.position.distanceTo(controls.target);
        raycaster.params.Points.threshold = Math.max(1.15, Math.min(3.2, camDist * 0.035 * pointSize));
      }

      raycaster.setFromCamera(mouse, activeCam);
      const intersects = raycaster.intersectObject(pointsRef.current);
      const clicked = findBestIntersectionNode(intersects);

      if (clicked) {
        onSelectTrack(clicked);
        flyToNode(clicked, true);
      }
    };

    const domElem = renderer.domElement;
    domElem.style.touchAction = "none";
    domElem.addEventListener("pointermove", handlePointerMove);
    domElem.addEventListener("pointerdown", handlePointerDown);
    domElem.addEventListener("pointerup", handlePointerUp);
    domElem.addEventListener("pointercancel", handlePointerCancel);
    domElem.addEventListener("dblclick", handleDoubleClick);

    const handleResize = () => {
      if (!containerRef.current || !rendererRef.current) return;
      const w = containerRef.current.clientWidth;
      const h = Math.max(1, containerRef.current.clientHeight);
      const asp = w / h;

      if (perspCameraRef.current) {
        perspCameraRef.current.aspect = asp;
        perspCameraRef.current.updateProjectionMatrix();
      }

      if (orthoCameraRef.current) {
        const frustumH = orthoCameraRef.current.top - orthoCameraRef.current.bottom;
        orthoCameraRef.current.left = (-frustumH * asp) / 2;
        orthoCameraRef.current.right = (frustumH * asp) / 2;
        orthoCameraRef.current.updateProjectionMatrix();
      }

      rendererRef.current.setSize(w, h);
    };
    window.addEventListener("resize", handleResize);
    const resizeObserver =
      typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(() => handleResize())
        : null;
    if (resizeObserver && containerRef.current) {
      resizeObserver.observe(containerRef.current);
    }

    let frameCount = 0;
    let lastTime = performance.now();
    let animId = 0;

    const sortPointsBackToFront = (
      activeCam: THREE.PerspectiveCamera | THREE.OrthographicCamera,
      force = false
    ) => {
      if (!pointsRef.current || !currentPosRef.current) return;
      const count = nodesRef.current.length;
      if (count === 0) return;

      const camPos = activeCam.position;
      const camTarget = controls.target;

      if (!force) {
        const posDistSq = camPos.distanceToSquared(lastSortCamPosRef.current);
        const targetDistSq = camTarget.distanceToSquared(lastSortCamTargetRef.current);
        if (posDistSq < 0.04 && targetDistSq < 0.04) {
          return;
        }
      }

      lastSortCamPosRef.current.copy(camPos);
      lastSortCamTargetRef.current.copy(camTarget);

      let indices = sortIndicesRef.current;
      let dists = sortDistancesRef.current;
      if (!indices || indices.length !== count) {
        indices = new Uint32Array(count);
        for (let i = 0; i < count; i++) indices[i] = i;
        sortIndicesRef.current = indices;
      }
      if (!dists || dists.length !== count) {
        dists = new Float32Array(count);
        sortDistancesRef.current = dists;
      }

      const pos = currentPosRef.current;
      const curNodes = nodesRef.current;
      const selId = selectedTrackIdRef.current;
      const isSearchActive =
        searchFilterActiveRef.current &&
        searchMatchingIdsRef.current &&
        searchMatchingIdsRef.current.size > 0;
      const searchMatches = searchMatchingIdsRef.current;

      const isConstelActive = constellationsEnabledRef.current && constellationNodeIdsRef.current !== null;
      const constelNodeIds = constellationNodeIdsRef.current;

      if (activeCam instanceof THREE.OrthographicCamera) {
        activeCam.getWorldDirection(tempDirRef.current);
        const dir = tempDirRef.current;
        for (let i = 0; i < count; i++) {
          const idx = i * 3;
          let d = pos[idx] * dir.x + pos[idx + 1] * dir.y + pos[idx + 2] * dir.z;
          if (isSearchActive && searchMatches && !searchMatches.has(curNodes[i]?.id)) {
            d -= 1e6;
          } else if (isConstelActive && constelNodeIds && i < constelNodeIds.length && constelNodeIds[i] < 0) {
            d -= 5e5;
          }
          dists[i] = d;
        }
        if (selId !== null) {
          for (let i = 0; i < count; i++) {
            if (curNodes[i]?.id === selId) {
              dists[i] = 1e9;
              break;
            }
          }
        }
        indices.sort((a, b) => dists[a] - dists[b]);
      } else {
        const cx = camPos.x;
        const cy = camPos.y;
        const cz = camPos.z;
        for (let i = 0; i < count; i++) {
          const idx = i * 3;
          const dx = pos[idx] - cx;
          const dy = pos[idx + 1] - cy;
          const dz = pos[idx + 2] - cz;
          let d = dx * dx + dy * dy + dz * dz;
          if (isSearchActive && searchMatches && !searchMatches.has(curNodes[i]?.id)) {
            d += 1e9;
          } else if (isConstelActive && constelNodeIds && i < constelNodeIds.length && constelNodeIds[i] < 0) {
            d += 5e8;
          }
          dists[i] = d;
        }
        if (selId !== null) {
          for (let i = 0; i < count; i++) {
            if (curNodes[i]?.id === selId) {
              dists[i] = -1.0;
              break;
            }
          }
        }
        indices.sort((a, b) => dists[b] - dists[a]);
      }

      const geom = pointsRef.current.geometry;
      let indexAttr = geom.getIndex() as THREE.BufferAttribute | null;
      if (!indexAttr || indexAttr.count !== count) {
        indexAttr = new THREE.BufferAttribute(indices, 1);
        geom.setIndex(indexAttr);
      } else {
        (indexAttr.array as Uint32Array).set(indices);
        indexAttr.needsUpdate = true;
      }
    };

    let rafStopped = false;
    const animate = () => {
      if (rafStopped || document.hidden) {
        animId = 0;
        return;
      }
      animId = requestAnimationFrame(animate);
      frameCount++;
      const now = performance.now();
      if (now - lastTime >= 600) {
        setFps(Math.min(144, Math.round((frameCount * 1000) / (now - lastTime))));
        frameCount = 0;
        lastTime = now;
      }

      // Interpolación fluida (morphing en VRAM a 120 FPS) al cambiar entre 2D/3D o algoritmos
      if (
        isMorphingRef.current &&
        currentPosRef.current &&
        startPosRef.current &&
        targetPosRef.current &&
        pointsRef.current
      ) {
        const elapsed = now - morphStartTimeRef.current;
        const duration = 240.0;
        const rawT = Math.min(1.0, elapsed / duration);
        // Cubic ease-out
        const ease = 1.0 - Math.pow(1.0 - rawT, 3);
        const cur = currentPosRef.current;
        const start = startPosRef.current;
        const target = targetPosRef.current;
        const len = cur.length;

        for (let i = 0; i < len; i++) {
          cur[i] = start[i] + (target[i] - start[i]) * ease;
        }

        const posAttr = pointsRef.current.geometry.getAttribute("position") as THREE.BufferAttribute | undefined;
        if (posAttr) {
          posAttr.needsUpdate = true;
        }

        if (rawT >= 1.0) {
          isMorphingRef.current = false;
          pointsRef.current.geometry.computeBoundingSphere();
        }
      }

      const activeCam = activeCameraRef.current || perspCamera;

      // Vuelo suave de cámara al localizar o hacer doble clic en una pista
      if (flyAnimRef.current && activeCam) {
        const anim = flyAnimRef.current;
        const elapsed = now - anim.startTime;
        const progress = Math.min(1.0, elapsed / anim.duration);
        const ease = 1.0 - Math.pow(1.0 - progress, 3);

        controls.target.lerpVectors(anim.startTarget, anim.endTarget, ease);
        activeCam.position.lerpVectors(anim.startCamPos, anim.endCamPos, ease);

        if (
          anim.startZoom !== undefined &&
          anim.endZoom !== undefined &&
          activeCam instanceof THREE.OrthographicCamera
        ) {
          activeCam.zoom = THREE.MathUtils.lerp(anim.startZoom, anim.endZoom, ease);
          activeCam.updateProjectionMatrix();
        }

        if (progress >= 1.0) {
          flyAnimRef.current = null;
        }
      }

      controls.update();

      // Ordenación por profundidad (Back-to-Front Depth Sorting) a 60-120 FPS
      // Permite que los bordes difuminados y translúcidos se mezclen suavemente
      // sin artefactos de oclusión, halos oscuros ni solapamientos invertidos en 3D
      const nowSort = performance.now();
      if (nowSort - lastSortTimeRef.current >= 32 || isMorphingRef.current) {
        lastSortTimeRef.current = nowSort;
        sortPointsBackToFront(activeCam, isMorphingRef.current);
      }

      if (!uniformsRef.current.uOrthoZoom) {
        uniformsRef.current.uOrthoZoom = { value: 1.0 };
      }
      if (activeCam instanceof THREE.OrthographicCamera) {
        uniformsRef.current.uOrthoZoom.value = activeCam.zoom || 1.0;
      } else {
        uniformsRef.current.uOrthoZoom.value = 1.0;
      }

      // Animación fluida de Carteles 3D (Hover / Reveal / Fade a 60-144 FPS)
      if (constellationsEnabledRef.current && constellationLabelSpritesRef.current.length > 0) {
        const hoverOnly = constellationLabelsHoverOnlyRef.current;
        const hoveredId =
          externalHoveredConstellationIdRef.current !== null &&
          externalHoveredConstellationIdRef.current !== undefined
            ? externalHoveredConstellationIdRef.current
            : hoveredConstellationIdInternalRef.current;
        const activeId = activeConstellationIdRef.current;

        for (let i = 0; i < constellationLabelSpritesRef.current.length; i++) {
          const sprite = constellationLabelSpritesRef.current[i];
          const cId = sprite.userData.clusterId;
          const isThisHovered = hoveredId === cId;
          // Si una constelación está activamente centrada/aislada, se ocultan todos los carteles 3D
          const shouldBeVisible = activeId === null && (!hoverOnly || isThisHovered);

          const targetOpacity = shouldBeVisible ? (isThisHovered ? 1.0 : 0.85) : 0.0;
          const targetScaleMult = shouldBeVisible ? (isThisHovered ? 1.08 : 1.0) : 0.001;
          const targetZOffset = isThisHovered ? 0.45 : 0.0;

          const mat = sprite.material as THREE.SpriteMaterial;
          mat.opacity = THREE.MathUtils.lerp(mat.opacity, targetOpacity, 0.16);

          const curScaleY = sprite.scale.y;
          const targetScaleY = sprite.userData.baseScaleY * targetScaleMult;
          const newScaleY = THREE.MathUtils.lerp(curScaleY, targetScaleY, 0.16);
          const aspect = sprite.userData.aspect || 1.0;
          sprite.scale.set(newScaleY * aspect, newScaleY, 1);

          // Elevación sutil al hacer hover
          const targetZ = sprite.userData.baseZ + targetZOffset;
          sprite.position.z = THREE.MathUtils.lerp(sprite.position.z, targetZ, 0.16);

          sprite.visible = mat.opacity > 0.02 && sprite.scale.y > 0.05;
        }
      }

      renderer.render(scene, activeCam);
    };
    const handleVisibilityChange = () => {
      if (document.hidden) {
        if (animId) {
          cancelAnimationFrame(animId);
          animId = 0;
        }
      } else if (!rafStopped && !animId) {
        lastTime = performance.now();
        frameCount = 0;
        animate();
      }
    };
    document.addEventListener("visibilitychange", handleVisibilityChange);
    animate();

    return () => {
      rafStopped = true;
      document.removeEventListener("visibilitychange", handleVisibilityChange);
      if (animId) cancelAnimationFrame(animId);
      resizeObserver?.disconnect();
      window.removeEventListener("resize", handleResize);
      domElem.removeEventListener("pointermove", handlePointerMove);
      domElem.removeEventListener("pointerdown", handlePointerDown);
      domElem.removeEventListener("pointerup", handlePointerUp);
      domElem.removeEventListener("pointercancel", handlePointerCancel);
      domElem.removeEventListener("dblclick", handleDoubleClick);
      flyToNodeRef.current = null;
      controls.dispose();
      gridHelper.dispose();
      geometry.dispose();
      material.dispose();
      sphereGeom.dispose();
      sphereMat.dispose();
      ringXYGeom.dispose();
      ringXZGeom.dispose();
      ringYZGeom.dispose();
      wireMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode) {
        renderer.domElement.parentNode.removeChild(renderer.domElement);
      }
      pointsRef.current = null;
      materialRef.current = null;
      sortIndicesRef.current = null;
      sortDistancesRef.current = null;
      sphereMeshRef.current = null;
      sphereWireframeRef.current = null;
      sphereWireMatRef.current = null;
      if (graduatedAxesGroupRef.current) {
        graduatedAxesGroupRef.current.traverse((obj) => {
          if (obj instanceof THREE.Sprite) {
            obj.material.map?.dispose();
            obj.material.dispose();
          } else if (obj instanceof THREE.Line || obj instanceof THREE.LineSegments) {
            obj.geometry.dispose();
            if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
            else obj.material.dispose();
          }
        });
      }
      graduatedAxesGroupRef.current = null;
      if (constellationsGroupRef.current) {
        constellationsGroupRef.current.traverse((obj) => {
          if (obj instanceof THREE.Sprite) {
            obj.material.map?.dispose();
            obj.material.dispose();
          } else if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.LineSegments) {
            obj.geometry.dispose();
            if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
            else obj.material.dispose();
          }
        });
      }
      constellationsGroupRef.current = null;
      currentPosRef.current = null;
      startPosRef.current = null;
      targetPosRef.current = null;
      lastLayoutKeyRef.current = "";
    };
  }, []);

  // Transición suave entre cámara de Perspectiva y Ortográfica manteniendo el encuadre
  useEffect(() => {
    const controls = controlsRef.current;
    const perspCam = perspCameraRef.current;
    const orthoCam = orthoCameraRef.current;
    const container = containerRef.current;
    if (!controls || !perspCam || !orthoCam || !container) return;

    const aspect = container.clientWidth / Math.max(1, container.clientHeight);
    const target = controls.target.clone();

    if (cameraProjection === "orthographic") {
      // Sincronización Perspectiva -> Ortográfica: calculamos altura visible al target
      const dist = Math.max(10, perspCam.position.distanceTo(target));
      const vFovRad = THREE.MathUtils.degToRad(perspCam.fov);
      const visibleHeight = 2 * dist * Math.tan(vFovRad / 2);

      orthoCam.left = (-visibleHeight * aspect) / 2;
      orthoCam.right = (visibleHeight * aspect) / 2;
      orthoCam.top = visibleHeight / 2;
      orthoCam.bottom = -visibleHeight / 2;
      orthoCam.zoom = 1;

      orthoCam.position.copy(perspCam.position);
      orthoCam.quaternion.copy(perspCam.quaternion);
      orthoCam.updateProjectionMatrix();

      controls.object = orthoCam;
      controls.minZoom = 0.15;
      controls.maxZoom = 25.0;
      activeCameraRef.current = orthoCam;
      if (!uniformsRef.current.uOrthoZoom) uniformsRef.current.uOrthoZoom = { value: 1.0 };
      uniformsRef.current.uOrthoZoom.value = 1.0;
    } else {
      // Sincronización Ortográfica -> Perspectiva: calculamos distancia equivalente para FOV 55º
      const currentOrthoHeight = (orthoCam.top - orthoCam.bottom) / Math.max(0.01, orthoCam.zoom);
      const vFovRad = THREE.MathUtils.degToRad(perspCam.fov);
      const equivalentDist = currentOrthoHeight / 2 / Math.tan(vFovRad / 2);

      const dir = new THREE.Vector3().subVectors(orthoCam.position, target);
      if (dir.lengthSq() < 0.001) {
        dir.set(0, 0, 1);
      } else {
        dir.normalize();
      }

      const clampedDist = Math.max(15, Math.min(280, equivalentDist));
      perspCam.position.copy(target).addScaledVector(dir, clampedDist);
      perspCam.quaternion.copy(orthoCam.quaternion);
      perspCam.aspect = aspect;
      perspCam.updateProjectionMatrix();

      controls.object = perspCam;
      controls.minDistance = 5;
      controls.maxDistance = 300;
      activeCameraRef.current = perspCam;
      if (!uniformsRef.current.uOrthoZoom) uniformsRef.current.uOrthoZoom = { value: 1.0 };
      uniformsRef.current.uOrthoZoom.value = 1.0;
    }

    controls.update();
  }, [cameraProjection]);

  // Alternar modo cámara 2D vs 3D
  useEffect(() => {
    const controls = controlsRef.current;
    const perspCam = perspCameraRef.current;
    const orthoCam = orthoCameraRef.current;
    if (!controls || !perspCam || !orthoCam) return;

    const currentCam = cameraProjection === "orthographic" ? orthoCam : perspCam;

    if (dimensions === 2) {
      currentCam.position.set(0, 0, 110);
      controls.target.set(0, 0, 0);
      controls.enableRotate = false;

      if (cameraProjection === "orthographic" && containerRef.current) {
        const aspect = containerRef.current.clientWidth / Math.max(1, containerRef.current.clientHeight);
        const h = 110;
        orthoCam.left = (-h * aspect) / 2;
        orthoCam.right = (h * aspect) / 2;
        orthoCam.top = h / 2;
        orthoCam.bottom = -h / 2;
        orthoCam.zoom = 1;
        orthoCam.updateProjectionMatrix();
      }
    } else {
      controls.enableRotate = true;
      if (Math.abs(currentCam.position.x) < 1 && Math.abs(currentCam.position.y) < 1) {
        currentCam.position.set(22, 24, 102);
      }
    }

    if (gridHelperRef.current) {
      gridHelperRef.current.visible = dimensions === 3;
    }

    controls.update();
  }, [dimensions, cameraProjection]);

  // Actualización reactiva de los Ejes Graduados con Marcas Numéricas en la escena WebGL (2D y 3D)
  useEffect(() => {
    const group = graduatedAxesGroupRef.current;
    if (!group) return;

    // Limpieza de objetos anteriores
    while (group.children.length > 0) {
      const child = group.children[0];
      group.remove(child);
      if (child instanceof THREE.Sprite) {
        child.material.map?.dispose();
        child.material.dispose();
      } else if (child instanceof THREE.Line || child instanceof THREE.LineSegments) {
        child.geometry.dispose();
        if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
        else child.material.dispose();
      }
    }

    if (dimensions === 2) {
      if (axesPosition === "border") {
        // --- 2D MODO BORDE: Reglas en márgenes inferior (y = -48) e izquierdo (x = -48) ---
        const lineGeomX = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(-45, -48, 0.5),
          new THREE.Vector3(45, -48, 0.5),
        ]);
        group.add(new THREE.Line(lineGeomX, new THREE.LineBasicMaterial({ color: 0xf43f5e, linewidth: 2, transparent: true, opacity: 0.88 })));

        const lineGeomY = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(-48, -45, 0.5),
          new THREE.Vector3(-48, 45, 0.5),
        ]);
        group.add(new THREE.Line(lineGeomY, new THREE.LineBasicMaterial({ color: 0x10b981, linewidth: 2, transparent: true, opacity: 0.88 })));

        // Ticks
        const tickPts: THREE.Vector3[] = [];
        const tickSteps = [-45, -22.5, 0, 22.5, 45];
        for (const val of tickSteps) {
          tickPts.push(new THREE.Vector3(val, -48, 0.5), new THREE.Vector3(val, -49.6, 0.5));
          tickPts.push(new THREE.Vector3(-48, val, 0.5), new THREE.Vector3(-49.6, val, 0.5));
        }
        const ticksGeom = new THREE.BufferGeometry().setFromPoints(tickPts);
        group.add(new THREE.LineSegments(ticksGeom, new THREE.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.75 })));

        // Sprites numéricos en X
        const spXMin = createTextSprite(rangeX.minFormatted, { color: "#fca5a5", borderColor: "rgba(244, 63, 94, 0.5)" });
        spXMin.position.set(-45, -51.5, 1);
        group.add(spXMin);

        const spXMid = createTextSprite(rangeX.centerFormatted, { color: "#e2e8f0", borderColor: "rgba(100, 116, 139, 0.5)" });
        spXMid.position.set(0, -51.5, 1);
        group.add(spXMid);

        const spXMax = createTextSprite(rangeX.maxFormatted, { color: "#fca5a5", borderColor: "rgba(244, 63, 94, 0.5)" });
        spXMax.position.set(45, -51.5, 1);
        group.add(spXMax);

        const titleX = createTextSprite(rangeX.shortLabel, {
          fontSize: 26,
          color: "#ffffff",
          bgColor: "rgba(225, 29, 72, 0.92)",
          borderColor: "#f43f5e",
          paddingX: 12,
          scaleMultiplier: 1.15,
        });
        titleX.position.set(0, -55.2, 1);
        group.add(titleX);

        // Sprites numéricos en Y
        const spYMin = createTextSprite(rangeY.minFormatted, { color: "#6ee7b7", borderColor: "rgba(16, 185, 129, 0.5)" });
        spYMin.position.set(-53.5, -45, 1);
        group.add(spYMin);

        const spYMid = createTextSprite(rangeY.centerFormatted, { color: "#e2e8f0", borderColor: "rgba(100, 116, 139, 0.5)" });
        spYMid.position.set(-53.5, 0, 1);
        group.add(spYMid);

        const spYMax = createTextSprite(rangeY.maxFormatted, { color: "#6ee7b7", borderColor: "rgba(16, 185, 129, 0.5)" });
        spYMax.position.set(-53.5, 45, 1);
        group.add(spYMax);

        const titleY = createTextSprite(rangeY.shortLabel, {
          fontSize: 26,
          color: "#ffffff",
          bgColor: "rgba(5, 150, 105, 0.92)",
          borderColor: "#10b981",
          paddingX: 12,
          scaleMultiplier: 1.15,
        });
        titleY.position.set(-53.5, 49.5, 1);
        group.add(titleY);

        // Cruz central tenue de referencia
        const crossPts = [
          new THREE.Vector3(-45, 0, -0.2), new THREE.Vector3(45, 0, -0.2),
          new THREE.Vector3(0, -45, -0.2), new THREE.Vector3(0, 45, -0.2),
        ];
        group.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(crossPts), new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.4 })));

      } else {
        // --- 2D MODO CENTRO: Cruz cartesiana pasando por el centro (0,0) ---
        const lineGeomX = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(-46, 0, 0.5),
          new THREE.Vector3(46, 0, 0.5),
        ]);
        group.add(new THREE.Line(lineGeomX, new THREE.LineBasicMaterial({ color: 0xf43f5e, linewidth: 2, transparent: true, opacity: 0.88 })));

        const lineGeomY = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(0, -46, 0.5),
          new THREE.Vector3(0, 46, 0.5),
        ]);
        group.add(new THREE.Line(lineGeomY, new THREE.LineBasicMaterial({ color: 0x10b981, linewidth: 2, transparent: true, opacity: 0.88 })));

        // Ticks perpendiculares
        const tickPts: THREE.Vector3[] = [];
        const tickSteps = [-45, -22.5, 0, 22.5, 45];
        for (const val of tickSteps) {
          tickPts.push(new THREE.Vector3(val, -1.2, 0.5), new THREE.Vector3(val, 1.2, 0.5));
          tickPts.push(new THREE.Vector3(-1.2, val, 0.5), new THREE.Vector3(1.2, val, 0.5));
        }
        const ticksGeom = new THREE.BufferGeometry().setFromPoints(tickPts);
        group.add(new THREE.LineSegments(ticksGeom, new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.75 })));

        // Sprites numéricos en X
        const spXMin = createTextSprite(rangeX.minFormatted, { color: "#fca5a5", borderColor: "rgba(244, 63, 94, 0.5)" });
        spXMin.position.set(-45, -3.4, 1);
        group.add(spXMin);

        const spXMid = createTextSprite(rangeX.centerFormatted, { color: "#e2e8f0", borderColor: "rgba(100, 116, 139, 0.5)" });
        spXMid.position.set(0, -3.4, 1);
        group.add(spXMid);

        const spXMax = createTextSprite(rangeX.maxFormatted, { color: "#fca5a5", borderColor: "rgba(244, 63, 94, 0.5)" });
        spXMax.position.set(45, -3.4, 1);
        group.add(spXMax);

        const titleX = createTextSprite(rangeX.shortLabel, {
          fontSize: 26,
          color: "#ffffff",
          bgColor: "rgba(225, 29, 72, 0.92)",
          borderColor: "#f43f5e",
          paddingX: 12,
          scaleMultiplier: 1.15,
        });
        titleX.position.set(51.5, 0, 1);
        group.add(titleX);

        // Sprites numéricos en Y
        const spYMin = createTextSprite(rangeY.minFormatted, { color: "#6ee7b7", borderColor: "rgba(16, 185, 129, 0.5)" });
        spYMin.position.set(-3.4, -45, 1);
        group.add(spYMin);

        const spYMid = createTextSprite(rangeY.centerFormatted, { color: "#e2e8f0", borderColor: "rgba(100, 116, 139, 0.5)" });
        spYMid.position.set(-3.4, 0, 1);
        group.add(spYMid);

        const spYMax = createTextSprite(rangeY.maxFormatted, { color: "#6ee7b7", borderColor: "rgba(16, 185, 129, 0.5)" });
        spYMax.position.set(-3.4, 45, 1);
        group.add(spYMax);

        const titleY = createTextSprite(rangeY.shortLabel, {
          fontSize: 26,
          color: "#ffffff",
          bgColor: "rgba(5, 150, 105, 0.92)",
          borderColor: "#10b981",
          paddingX: 12,
          scaleMultiplier: 1.15,
        });
        titleY.position.set(0, 51.5, 1);
        group.add(titleY);
      }

    } else {
      // --- MODO 3D ---
      if (axesPosition === "border") {
        // --- 3D MODO BORDE: Caja delimitadora perimetral (Bounding Box Cage) ---
        // Vértice base de referencia: (-48, -48, -48)
        const minC = -48;
        const maxC = 48;

        // 1. Eje X Principal (Rojo) en arista inferior: de (-48, -48, -48) a (48, -48, -48)
        const lineX = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(minC, minC, minC),
          new THREE.Vector3(maxC, minC, minC),
        ]);
        group.add(new THREE.Line(lineX, new THREE.LineBasicMaterial({ color: 0xf43f5e, linewidth: 2, transparent: true, opacity: 0.9 })));

        // 2. Eje Y Principal (Verde) columna vertical en esquina: de (-48, -48, -48) a (-48, 48, -48)
        const lineY = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(minC, minC, minC),
          new THREE.Vector3(minC, maxC, minC),
        ]);
        group.add(new THREE.Line(lineY, new THREE.LineBasicMaterial({ color: 0x10b981, linewidth: 2, transparent: true, opacity: 0.9 })));

        // 3. Eje Z Principal (Azul) arista de profundidad: de (-48, -48, -48) a (-48, -48, 48)
        const lineZ = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(minC, minC, minC),
          new THREE.Vector3(minC, minC, maxC),
        ]);
        group.add(new THREE.Line(lineZ, new THREE.LineBasicMaterial({ color: 0x38bdf8, linewidth: 2, transparent: true, opacity: 0.9 })));

        // 4. Aristas complementarias de la caja delimitadora (Wireframe Box de 12 aristas)
        const cagePts: THREE.Vector3[] = [
          // Cara superior (y = maxC)
          new THREE.Vector3(minC, maxC, minC), new THREE.Vector3(maxC, maxC, minC),
          new THREE.Vector3(maxC, maxC, minC), new THREE.Vector3(maxC, maxC, maxC),
          new THREE.Vector3(maxC, maxC, maxC), new THREE.Vector3(minC, maxC, maxC),
          new THREE.Vector3(minC, maxC, maxC), new THREE.Vector3(minC, maxC, minC),

          // Cara inferior (y = minC) aristas restantes
          new THREE.Vector3(maxC, minC, minC), new THREE.Vector3(maxC, minC, maxC),
          new THREE.Vector3(maxC, minC, maxC), new THREE.Vector3(minC, minC, maxC),

          // Columnas verticales restantes
          new THREE.Vector3(maxC, minC, minC), new THREE.Vector3(maxC, maxC, minC),
          new THREE.Vector3(maxC, minC, maxC), new THREE.Vector3(maxC, maxC, maxC),
          new THREE.Vector3(minC, minC, maxC), new THREE.Vector3(minC, maxC, maxC),
        ];
        const cageGeom = new THREE.BufferGeometry().setFromPoints(cagePts);
        group.add(new THREE.LineSegments(cageGeom, new THREE.LineBasicMaterial({ color: 0x334155, transparent: true, opacity: 0.3 })));

        // Ticks en las 3 aristas principales del borde
        const ticksBorderPts: THREE.Vector3[] = [];
        const steps3D = [-45, 0, 45];
        for (const val of steps3D) {
          ticksBorderPts.push(new THREE.Vector3(val, minC, minC), new THREE.Vector3(val, minC - 1.8, minC));
          ticksBorderPts.push(new THREE.Vector3(minC, val, minC), new THREE.Vector3(minC - 1.8, val, minC));
          ticksBorderPts.push(new THREE.Vector3(minC, minC, val), new THREE.Vector3(minC - 1.8, minC, val));
        }
        const ticksBorderGeom = new THREE.BufferGeometry().setFromPoints(ticksBorderPts);
        group.add(new THREE.LineSegments(ticksBorderGeom, new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.8 })));

        // Sprites Eje X en el borde inferior
        const spXMin = createTextSprite(rangeX.minFormatted, { color: "#fca5a5", borderColor: "rgba(244, 63, 94, 0.5)" });
        spXMin.position.set(-45, minC - 3.8, minC);
        group.add(spXMin);

        const spXMid = createTextSprite(rangeX.centerFormatted, { color: "#e2e8f0", borderColor: "rgba(100, 116, 139, 0.5)" });
        spXMid.position.set(0, minC - 3.8, minC);
        group.add(spXMid);

        const spXMax = createTextSprite(rangeX.maxFormatted, { color: "#fca5a5", borderColor: "rgba(244, 63, 94, 0.5)" });
        spXMax.position.set(45, minC - 3.8, minC);
        group.add(spXMax);

        const title3DX = createTextSprite(rangeX.shortLabel, {
          fontSize: 26,
          color: "#ffffff",
          bgColor: "rgba(225, 29, 72, 0.92)",
          borderColor: "#f43f5e",
          paddingX: 12,
          scaleMultiplier: 1.15,
        });
        title3DX.position.set(maxC + 5.5, minC, minC);
        group.add(title3DX);

        // Sprites Eje Y en la columna vertical del borde
        const spYMin = createTextSprite(rangeY.minFormatted, { color: "#6ee7b7", borderColor: "rgba(16, 185, 129, 0.5)" });
        spYMin.position.set(minC - 4.2, -45, minC);
        group.add(spYMin);

        const spYMid = createTextSprite(rangeY.centerFormatted, { color: "#e2e8f0", borderColor: "rgba(100, 116, 139, 0.5)" });
        spYMid.position.set(minC - 4.2, 0, minC);
        group.add(spYMid);

        const spYMax = createTextSprite(rangeY.maxFormatted, { color: "#6ee7b7", borderColor: "rgba(16, 185, 129, 0.5)" });
        spYMax.position.set(minC - 4.2, 45, minC);
        group.add(spYMax);

        const title3DY = createTextSprite(rangeY.shortLabel, {
          fontSize: 26,
          color: "#ffffff",
          bgColor: "rgba(5, 150, 105, 0.92)",
          borderColor: "#10b981",
          paddingX: 12,
          scaleMultiplier: 1.15,
        });
        title3DY.position.set(minC, maxC + 5.5, minC);
        group.add(title3DY);

        // Sprites Eje Z en la arista de profundidad del borde
        const spZMin = createTextSprite(rangeZ.minFormatted, { color: "#7dd3fc", borderColor: "rgba(56, 189, 248, 0.5)" });
        spZMin.position.set(minC - 4.2, minC, -45);
        group.add(spZMin);

        const spZMid = createTextSprite(rangeZ.centerFormatted, { color: "#e2e8f0", borderColor: "rgba(100, 116, 139, 0.5)" });
        spZMid.position.set(minC - 4.2, minC, 0);
        group.add(spZMid);

        const spZMax = createTextSprite(rangeZ.maxFormatted, { color: "#7dd3fc", borderColor: "rgba(56, 189, 248, 0.5)" });
        spZMax.position.set(minC - 4.2, minC, 45);
        group.add(spZMax);

        const title3DZ = createTextSprite(rangeZ.shortLabel, {
          fontSize: 26,
          color: "#ffffff",
          bgColor: "rgba(2, 132, 199, 0.92)",
          borderColor: "#38bdf8",
          paddingX: 12,
          scaleMultiplier: 1.15,
        });
        title3DZ.position.set(minC, minC, maxC + 5.5);
        group.add(title3DZ);

      } else {
        // --- 3D MODO CENTRO: Trípode cruzando el origen (0,0,0) ---
        const lineX = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(-46, 0, 0),
          new THREE.Vector3(46, 0, 0),
        ]);
        group.add(new THREE.Line(lineX, new THREE.LineBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.85 })));

        const lineY = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(0, -46, 0),
          new THREE.Vector3(0, 46, 0),
        ]);
        group.add(new THREE.Line(lineY, new THREE.LineBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.85 })));

        const lineZ = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(0, 0, -46),
          new THREE.Vector3(0, 0, 46),
        ]);
        group.add(new THREE.Line(lineZ, new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.85 })));

        // Ticks 3D perpendiculares
        const ticks3DPts: THREE.Vector3[] = [];
        const steps3D = [-45, 0, 45];
        for (const val of steps3D) {
          ticks3DPts.push(new THREE.Vector3(val, -1.2, 0), new THREE.Vector3(val, 1.2, 0));
          ticks3DPts.push(new THREE.Vector3(-1.2, val, 0), new THREE.Vector3(1.2, val, 0));
          ticks3DPts.push(new THREE.Vector3(-1.2, 0, val), new THREE.Vector3(1.2, 0, val));
        }
        const ticks3DGeom = new THREE.BufferGeometry().setFromPoints(ticks3DPts);
        group.add(new THREE.LineSegments(ticks3DGeom, new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.7 })));

        // Sprites X
        const spXMin = createTextSprite(rangeX.minFormatted, { color: "#fca5a5", borderColor: "rgba(244, 63, 94, 0.5)" });
        spXMin.position.set(-45, -3.2, 0);
        group.add(spXMin);

        const spXMid = createTextSprite(rangeX.centerFormatted, { color: "#e2e8f0", borderColor: "rgba(100, 116, 139, 0.5)" });
        spXMid.position.set(0, -3.2, 0);
        group.add(spXMid);

        const spXMax = createTextSprite(rangeX.maxFormatted, { color: "#fca5a5", borderColor: "rgba(244, 63, 94, 0.5)" });
        spXMax.position.set(45, -3.2, 0);
        group.add(spXMax);

        const title3DX = createTextSprite(rangeX.shortLabel, {
          fontSize: 26,
          color: "#ffffff",
          bgColor: "rgba(225, 29, 72, 0.92)",
          borderColor: "#f43f5e",
          paddingX: 12,
          scaleMultiplier: 1.15,
        });
        title3DX.position.set(51.5, 0, 0);
        group.add(title3DX);

        // Sprites Y
        const spYMin = createTextSprite(rangeY.minFormatted, { color: "#6ee7b7", borderColor: "rgba(16, 185, 129, 0.5)" });
        spYMin.position.set(-3.2, -45, 0);
        group.add(spYMin);

        const spYMid = createTextSprite(rangeY.centerFormatted, { color: "#e2e8f0", borderColor: "rgba(100, 116, 139, 0.5)" });
        spYMid.position.set(-3.2, 0, 0);
        group.add(spYMid);

        const spYMax = createTextSprite(rangeY.maxFormatted, { color: "#6ee7b7", borderColor: "rgba(16, 185, 129, 0.5)" });
        spYMax.position.set(-3.2, 45, 0);
        group.add(spYMax);

        const title3DY = createTextSprite(rangeY.shortLabel, {
          fontSize: 26,
          color: "#ffffff",
          bgColor: "rgba(5, 150, 105, 0.92)",
          borderColor: "#10b981",
          paddingX: 12,
          scaleMultiplier: 1.15,
        });
        title3DY.position.set(0, 51.5, 0);
        group.add(title3DY);

        // Sprites Z
        const spZMin = createTextSprite(rangeZ.minFormatted, { color: "#7dd3fc", borderColor: "rgba(56, 189, 248, 0.5)" });
        spZMin.position.set(0, -3.2, -45);
        group.add(spZMin);

        const spZMid = createTextSprite(rangeZ.centerFormatted, { color: "#e2e8f0", borderColor: "rgba(100, 116, 139, 0.5)" });
        spZMid.position.set(0, -3.2, 0);
        group.add(spZMid);

        const spZMax = createTextSprite(rangeZ.maxFormatted, { color: "#7dd3fc", borderColor: "rgba(56, 189, 248, 0.5)" });
        spZMax.position.set(0, -3.2, 45);
        group.add(spZMax);

        const title3DZ = createTextSprite(rangeZ.shortLabel, {
          fontSize: 26,
          color: "#ffffff",
          bgColor: "rgba(2, 132, 199, 0.92)",
          borderColor: "#38bdf8",
          paddingX: 12,
          scaleMultiplier: 1.15,
        });
        title3DZ.position.set(0, 0, 51.5);
        group.add(title3DZ);
      }
    }

    return () => {
      while (group.children.length > 0) {
        const child = group.children[0];
        group.remove(child);
        if (child instanceof THREE.Sprite) {
          child.material.map?.dispose();
          child.material.dispose();
        } else if (child instanceof THREE.Line || child instanceof THREE.LineSegments) {
          child.geometry.dispose();
          if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
          else child.material.dispose();
        }
      }
    };
  }, [dimensions, axesPosition, rangeX, rangeY, rangeZ]);

  // Firma ligera del conjunto de pistas (no cambia cuando solo varían las coordenadas x, y, z)
  const tracksSignature =
    nodes.length > 0
      ? `${nodes.length}:${nodes[0].id}:${nodes[nodes.length - 1].id}:${nodes[0].metrics?.bpm ?? 0}`
      : "0";

  // 1. Actualizar posiciones (con transición suave de morphing en GPU cuando cambia la proyección o 2D/3D)
  useEffect(() => {
    const points = pointsRef.current;
    if (!points) return;

    const count = nodes.length;
    const len = count * 3;
    const geom = points.geometry;
    const posAttr = geom.getAttribute("position");

    const needsFreshBuffer =
      !posAttr ||
      posAttr.count !== count ||
      !currentPosRef.current ||
      currentPosRef.current.length !== len ||
      !startPosRef.current ||
      !targetPosRef.current ||
      lastLayoutKeyRef.current !== tracksSignature;

    if (needsFreshBuffer) {
      // Carga inicial o cambio del número de pistas: asignación directa sin morphing
      const cur = new Float32Array(len);
      const start = new Float32Array(len);
      const target = new Float32Array(len);

      for (let i = 0; i < count; i++) {
        const n = nodes[i];
        const x = n.x;
        const y = n.y;
        const z = dimensions === 2 ? 0 : n.z;
        const idx = i * 3;
        cur[idx] = x;
        cur[idx + 1] = y;
        cur[idx + 2] = z;
        target[idx] = x;
        target[idx + 1] = y;
        target[idx + 2] = z;
      }

      currentPosRef.current = cur;
      startPosRef.current = start;
      targetPosRef.current = target;
      lastLayoutKeyRef.current = tracksSignature;
      isMorphingRef.current = false;

      geom.setAttribute("position", new THREE.BufferAttribute(cur, 3));
      geom.computeBoundingSphere();

      const indexArray = new Uint32Array(count);
      for (let i = 0; i < count; i++) indexArray[i] = i;
      geom.setIndex(new THREE.BufferAttribute(indexArray, 1));
      sortIndicesRef.current = indexArray;
      sortDistancesRef.current = new Float32Array(count);
      lastSortCamPosRef.current.set(Infinity, Infinity, Infinity);
      return;
    }

    // Cambio de algoritmo o alternancia 2D <-> 3D sobre la misma librería: iniciar morphing a 120 FPS
    const cur = currentPosRef.current;
    const start = startPosRef.current;
    const target = targetPosRef.current;
    if (!cur || !start || !target) return;

    start.set(cur);
    let anyDiff = false;
    for (let i = 0; i < count; i++) {
      const n = nodes[i];
      const tx = n.x;
      const ty = n.y;
      const tz = dimensions === 2 ? 0 : n.z;
      const idx = i * 3;
      if (Math.abs(cur[idx] - tx) > 1e-4 || Math.abs(cur[idx + 1] - ty) > 1e-4 || Math.abs(cur[idx + 2] - tz) > 1e-4) {
        anyDiff = true;
      }
      target[idx] = tx;
      target[idx + 1] = ty;
      target[idx + 2] = tz;
    }

    if (anyDiff) {
      morphStartTimeRef.current = performance.now();
      isMorphingRef.current = true;
    }
  }, [nodes, dimensions, tracksSignature]);

  // 2. Actualizar búfer de colores únicamente cuando cambia la métrica de color, el mapa de color, el escalado, el dataset o las constelaciones
  useEffect(() => {
    const points = pointsRef.current;
    if (!points) return;

    const count = nodes.length;
    const geom = points.geometry;

    if (count === 0) {
      geom.setAttribute("customColor", new THREE.BufferAttribute(new Float32Array(0), 3));
      return;
    }

    const colors = new Float32Array(count * 3);

    if (
      constellationsEnabled &&
      colorByConstellation &&
      constellationData &&
      constellationData.node_cluster_ids.length === count
    ) {
      // Construir tabla rápida cluster_id -> [r, g, b]
      const clusterColorMap = new Map<number, [number, number, number]>();
      const tmpColor = new THREE.Color();
      for (const c of constellationData.clusters) {
        tmpColor.set(c.color);
        clusterColorMap.set(c.cluster_id, [tmpColor.r, tmpColor.g, tmpColor.b]);
      }
      const noiseRgb: [number, number, number] = [0.24, 0.29, 0.38];

      const clusterIds = constellationData.node_cluster_ids;
      for (let i = 0; i < count; i++) {
        const cid = clusterIds[i];
        const rgb = cid >= 0 ? clusterColorMap.get(cid) ?? noiseRgb : noiseRgb;
        const idx = i * 3;
        colors[idx] = rgb[0];
        colors[idx + 1] = rgb[1];
        colors[idx + 2] = rgb[2];
      }
    } else if (colorByLyricTheme) {
      const themeColorMap = new Map<number, [number, number, number]>();
      const tmpColor = new THREE.Color();
      for (const theme of CANONICAL_LYRIC_THEMES) {
        tmpColor.set(theme.color_hex);
        themeColorMap.set(theme.id, [tmpColor.r, tmpColor.g, tmpColor.b]);
      }
      const unanalyzedRgb: [number, number, number] = [0.24, 0.28, 0.36];
      for (let i = 0; i < count; i++) {
        const tid = nodes[i].lyric_macro_theme_id ?? 0;
        const rgb = tid > 0 ? themeColorMap.get(tid) ?? unanalyzedRgb : unanalyzedRgb;
        const idx = i * 3;
        colors[idx] = rgb[0];
        colors[idx + 1] = rgb[1];
        colors[idx + 2] = rgb[2];
      }
    } else if (colorByMacroGenre) {
      const genreColorMap = new Map<number, [number, number, number]>();
      const tmpColor = new THREE.Color();
      for (const mg of CANONICAL_MACRO_GENRES) {
        tmpColor.set(mg.color_hex);
        genreColorMap.set(mg.id, [tmpColor.r, tmpColor.g, tmpColor.b]);
      }
      const unclassifiedRgb: [number, number, number] = [0.24, 0.28, 0.36];
      for (let i = 0; i < count; i++) {
        const gid = nodes[i].macro_genre_id ?? 0;
        const rgb = gid > 0 ? genreColorMap.get(gid) ?? unclassifiedRgb : unclassifiedRgb;
        const idx = i * 3;
        colors[idx] = rgb[0];
        colors[idx + 1] = rgb[1];
        colors[idx + 2] = rgb[2];
      }
    } else {
      const rawMetricValues = new Array<number>(count);
      for (let i = 0; i < count; i++) {
        const m = nodes[i].metrics;
        const fallbackField =
          resolvedColorMetric === "user_play_count"
            ? nodes[i].user_play_count ?? 0
            : resolvedColorMetric === "user_rating"
            ? nodes[i].user_rating ?? 0
            : resolvedColorMetric === "year"
            ? nodes[i].year ?? 0
            : 0;
        rawMetricValues[i] = m?.[resolvedColorMetric] ?? fallbackField;
      }

      const { normalized01 } = scaleMetricArray(rawMetricValues, effectiveColorScaling);
      for (let i = 0; i < count; i++) {
        const rgb = sampleColormap(normalized01[i], colormap);
        const idx = i * 3;
        colors[idx] = rgb[0];
        colors[idx + 1] = rgb[1];
        colors[idx + 2] = rgb[2];
      }
    }

    const colorAttr = geom.getAttribute("customColor") as THREE.BufferAttribute | undefined;
    if (!colorAttr || colorAttr.count !== count) {
      geom.setAttribute("customColor", new THREE.BufferAttribute(colors, 3));
    } else {
      (colorAttr.array as Float32Array).set(colors);
      colorAttr.needsUpdate = true;
    }
  }, [
    nodes,
    tracksSignature,
    colorMetric,
    resolvedColorMetric,
    colormap,
    scaling,
    effectiveColorScaling,
    constellationsEnabled,
    colorByConstellation,
    constellationData,
    colorByLyricTheme,
    colorByMacroGenre,
  ]);

  // 3. Actualizar tamaño y estado de selección sin recalcular colores ni posiciones (reutilizando VBOs)
  useEffect(() => {
    const points = pointsRef.current;
    if (!points) return;

    const count = nodes.length;
    const geom = points.geometry;

    if (count === 0) {
      geom.setAttribute("size", new THREE.BufferAttribute(new Float32Array(0), 1));
      geom.setAttribute("isSelected", new THREE.BufferAttribute(new Float32Array(0), 1));
      return;
    }

    let sizeAttr = geom.getAttribute("size") as THREE.BufferAttribute | undefined;
    if (!sizeAttr || sizeAttr.count !== count) {
      sizeAttr = new THREE.BufferAttribute(new Float32Array(count), 1);
      geom.setAttribute("size", sizeAttr);
    }
    const sizes = sizeAttr.array as Float32Array;

    let selAttr = geom.getAttribute("isSelected") as THREE.BufferAttribute | undefined;
    if (!selAttr || selAttr.count !== count) {
      selAttr = new THREE.BufferAttribute(new Float32Array(count), 1);
      geom.setAttribute("isSelected", selAttr);
    }
    const selectedFlags = selAttr.array as Float32Array;

    let minLogPlays = 0.0;
    let logSpan = 0.0;
    if (sizeByPlaycount) {
      let rangeMin = 0;
      let rangeMax = 0;
      if (playcountSizeRange) {
        rangeMin = Math.max(0, playcountSizeRange.min);
        rangeMax = Math.max(rangeMin, playcountSizeRange.max);
      } else {
        rangeMin = Infinity;
        rangeMax = 0;
        for (let i = 0; i < count; i++) {
          const p = Math.max(0, nodes[i].user_play_count ?? 0);
          if (p < rangeMin) rangeMin = p;
          if (p > rangeMax) rangeMax = p;
        }
        if (!Number.isFinite(rangeMin)) rangeMin = 0;
      }
      minLogPlays = Math.log1p(rangeMin);
      logSpan = Math.log1p(rangeMax) - minLogPlays;
    }

    for (let i = 0; i < count; i++) {
      if (sizeByPlaycount) {
        const plays = Math.max(0, nodes[i].user_play_count ?? 0);
        const rating = nodes[i].user_rating ?? 0;
        const ratingBonus = rating >= 4.5 ? 0.55 : rating >= 3.5 ? 0.30 : 0.0;
        if (logSpan > 1e-6) {
          const t = Math.max(0, Math.min(1, (Math.log1p(plays) - minLogPlays) / logSpan));
          sizes[i] = pointSize * (0.65 + t * 1.85) + ratingBonus;
        } else {
          sizes[i] = (plays <= 0 ? pointSize * 0.65 : pointSize) + ratingBonus;
        }
      } else {
        sizes[i] = pointSize;
      }
      selectedFlags[i] = nodes[i].id === selectedTrackId ? 1.0 : 0.0;
    }

    sizeAttr.needsUpdate = true;
    selAttr.needsUpdate = true;
    lastSortCamPosRef.current.set(Infinity, Infinity, Infinity);
  }, [nodes, tracksSignature, pointSize, selectedTrackId, sizeByPlaycount, playcountSizeRange]);

  // 4. Actualizar búfer de distancias acústicas SAA para el shader (reutilizando VBO)
  useEffect(() => {
    const points = pointsRef.current;
    if (!points) return;

    const count = nodes.length;
    const geom = points.geometry;

    if (count === 0) {
      geom.setAttribute("acousticDist", new THREE.BufferAttribute(new Float32Array(0), 1));
      return;
    }

    let distAttr = geom.getAttribute("acousticDist") as THREE.BufferAttribute | undefined;
    if (!distAttr || distAttr.count !== count) {
      distAttr = new THREE.BufferAttribute(new Float32Array(count), 1);
      geom.setAttribute("acousticDist", distAttr);
    }
    const dists = distAttr.array as Float32Array;

    if (acousticDistances && acousticDistances.length === count) {
      dists.set(acousticDistances);
    } else {
      dists.fill(0.0);
    }

    distAttr.needsUpdate = true;
  }, [nodes, tracksSignature, acousticDistances]);

  // 4b. Actualizar búfer de coincidencias de búsqueda o aislamiento de constelación para el shader
  useEffect(() => {
    const points = pointsRef.current;
    if (!points) return;

    const count = nodes.length;
    const geom = points.geometry;

    if (count === 0) {
      geom.setAttribute("isSearchMatch", new THREE.BufferAttribute(new Float32Array(0), 1));
      return;
    }

    let matchAttr = geom.getAttribute("isSearchMatch") as THREE.BufferAttribute | undefined;
    if (!matchAttr || matchAttr.count !== count) {
      matchAttr = new THREE.BufferAttribute(new Float32Array(count), 1);
      geom.setAttribute("isSearchMatch", matchAttr);
    }

    const arr = matchAttr.array as Float32Array;
    const hasSearch = searchFilterActive && searchMatchingIds && searchMatchingIds.size > 0;
    const hasThemeFilter = lyricThemeFilterId !== null && lyricThemeFilterId !== undefined;
    const hasGenreFilter = macroGenreFilterId !== null && macroGenreFilterId !== undefined;

    if (hasSearch || hasThemeFilter || hasGenreFilter) {
      for (let i = 0; i < count; i++) {
        const okSearch = !hasSearch || searchMatchingIds!.has(nodes[i].id);
        const okTheme = !hasThemeFilter || (nodes[i].lyric_macro_theme_id ?? 0) === lyricThemeFilterId;
        const okGenre = !hasGenreFilter || (nodes[i].macro_genre_id ?? 0) === macroGenreFilterId;
        arr[i] = okSearch && okTheme && okGenre ? 1.0 : 0.0;
      }
    } else if (
      constellationsEnabled &&
      activeConstellationId !== null &&
      constellationData &&
      constellationData.node_cluster_ids.length === count
    ) {
      const cids = constellationData.node_cluster_ids;
      for (let i = 0; i < count; i++) {
        arr[i] = cids[i] === activeConstellationId ? 1.0 : 0.0;
      }
    } else {
      arr.fill(0.0);
    }
    matchAttr.needsUpdate = true;
  }, [
    nodes,
    tracksSignature,
    searchFilterActive,
    searchMatchingIds,
    lyricThemeFilterId,
    macroGenreFilterId,
    constellationsEnabled,
    activeConstellationId,
    constellationData,
  ]);

  // 4c. Actualizar búfer de pertenencia a constelación para el shader (isConstellationTrack)
  useEffect(() => {
    const points = pointsRef.current;
    if (!points) return;

    const count = nodes.length;
    const geom = points.geometry;

    if (count === 0) {
      geom.setAttribute("isConstellationTrack", new THREE.BufferAttribute(new Float32Array(0), 1));
      return;
    }

    let trackAttr = geom.getAttribute("isConstellationTrack") as THREE.BufferAttribute | undefined;
    if (!trackAttr || trackAttr.count !== count) {
      trackAttr = new THREE.BufferAttribute(new Float32Array(count), 1);
      geom.setAttribute("isConstellationTrack", trackAttr);
    }

    const arr = trackAttr.array as Float32Array;
    if (
      constellationsEnabled &&
      constellationData &&
      constellationData.node_cluster_ids.length === count
    ) {
      const cids = constellationData.node_cluster_ids;
      for (let i = 0; i < count; i++) {
        arr[i] = cids[i] >= 0 ? 1.0 : 0.0;
      }
    } else {
      arr.fill(0.0);
    }
    trackAttr.needsUpdate = true;
    lastSortCamPosRef.current.set(Infinity, Infinity, Infinity);
  }, [nodes, tracksSignature, constellationsEnabled, constellationData]);

  // 5. Actualizar la Esfera 3D y parámetros uniformes del Shader
  useEffect(() => {
    const hasThemeFilter = lyricThemeFilterId !== null && lyricThemeFilterId !== undefined;
    const hasGenreFilter = macroGenreFilterId !== null && macroGenreFilterId !== undefined;
    uniformsRef.current.uFilterHideNonMatches.value =
      (searchFilterActive || hasThemeFilter || hasGenreFilter) && searchHideNonMatches ? 1 : 0;
    uniformsRef.current.uConstellationsEnabled.value = constellationsEnabled ? 1 : 0;

    const selNode = nodes.find((n) => n.id === selectedTrackId);
    const isConstellationIsolated =
      constellationsEnabled &&
      activeConstellationId !== null &&
      constellationData !== null &&
      constellationData !== undefined;

    if (!sphereActive || !selNode) {
      if (
        (searchFilterActive && searchMatchingIds && searchMatchingIds.size > 0) ||
        hasThemeFilter ||
        hasGenreFilter ||
        isConstellationIsolated
      ) {
        uniformsRef.current.uFilterMode.value = 3;
      } else {
        uniformsRef.current.uFilterMode.value = 0;
      }
      if (sphereMeshRef.current && sphereWireframeRef.current) {
        sphereMeshRef.current.visible = false;
        sphereWireframeRef.current.visible = false;
      }
      return;
    }

    const center = new THREE.Vector3(selNode.x, selNode.y, dimensions === 2 ? 0 : selNode.z);
    uniformsRef.current.uSphereCenter.value.copy(center);
    uniformsRef.current.uSphereRadius.value = sphereRadius;
    uniformsRef.current.uAcousticThreshold.value = acousticThreshold;
    uniformsRef.current.uFilterMode.value = sphereMode === "visual" ? 1 : 2;

    if (sphereMeshRef.current && sphereWireframeRef.current) {
      const isVisual = sphereMode === "visual";
      const hexColor = isVisual ? 0x38bdf8 : 0xa855f7; // Cyan en Visual 3D, Violeta neón en SAA
      (sphereMeshRef.current.material as THREE.MeshBasicMaterial).color.setHex(hexColor);
      if (sphereWireMatRef.current) {
        sphereWireMatRef.current.color.setHex(hexColor);
      }

      sphereMeshRef.current.position.copy(center);
      sphereWireframeRef.current.position.copy(center);

      const r = isVisual ? sphereRadius : Math.max(8.0, sphereRadius * 0.85);
      const scaleZ = dimensions === 2 ? 0.001 : r;
      sphereMeshRef.current.scale.set(r, r, scaleZ);
      sphereWireframeRef.current.scale.set(r, r, scaleZ);

      // En 2D sólo mostramos el anillo ecuatorial XY; en 3D mostramos los 3 anillos ortogonales
      sphereWireframeRef.current.children.forEach((child, idx) => {
        child.visible = idx === 0 ? true : dimensions === 3;
      });

      sphereMeshRef.current.visible = true;
      sphereWireframeRef.current.visible = true;
    }

    lastSortCamPosRef.current.set(Infinity, Infinity, Infinity);
  }, [
    sphereActive,
    sphereMode,
    sphereRadius,
    acousticThreshold,
    selectedTrackId,
    nodes,
    dimensions,
    searchFilterActive,
    searchMatchingIds,
    searchHideNonMatches,
    lyricThemeFilterId,
    macroGenreFilterId,
    constellationsEnabled,
    activeConstellationId,
    constellationData,
  ]);

  // 6. Animación suave de cámara (Fly-To) al localizar una pista externamente
  useEffect(() => {
    if (!locateTargetNode) return;
    if (flyToNodeRef.current) {
      flyToNodeRef.current(locateTargetNode, true);
    }
  }, [locateTargetNode, dimensions]);

  // 7. Vuelo suave de cámara (Fly-To) al seleccionar o enfocar una Constelación completa
  useEffect(() => {
    if (!flyTargetConstellation) return;
    const controls = controlsRef.current;
    const activeCam = activeCameraRef.current;
    if (!controls || !activeCam) return;

    const [cx, cy, cz] = flyTargetConstellation.centroid;
    const targetPos = new THREE.Vector3(cx, cy, dimensions === 2 ? 0 : cz);

    const startTarget = controls.target.clone();
    const startCamPos = activeCam.position.clone();
    const camOffset = new THREE.Vector3().subVectors(startCamPos, startTarget);

    let currentDist = camOffset.length();
    if (currentDist < 0.001) {
      camOffset.set(0, 0, 45);
      currentDist = 45;
    }

    const desiredDist = Math.max(26.0, Math.min(88.0, flyTargetConstellation.bounding_radius * 2.35));
    camOffset.normalize().multiplyScalar(desiredDist);
    const endCamPos = new THREE.Vector3().addVectors(targetPos, camOffset);

    let startZoom: number | undefined;
    let endZoom: number | undefined;
    if (activeCam instanceof THREE.OrthographicCamera) {
      startZoom = activeCam.zoom || 1.0;
      endZoom = Math.max(1.15, Math.min(4.2, 52.0 / Math.max(12.0, flyTargetConstellation.bounding_radius * 2.0)));
    }

    flyAnimRef.current = {
      startTarget,
      endTarget: targetPos,
      startCamPos,
      endCamPos,
      startZoom,
      endZoom,
      startTime: performance.now(),
      duration: 480,
    };
  }, [flyTargetConstellation, dimensions]);

  // 8. Renderizado 3D de Constelaciones Sonoras (Envolventes Convexas P85, Esqueleto Estelar MST y Etiquetas 3D)
  useEffect(() => {
    const group = constellationsGroupRef.current;
    if (!group) return;

    // Liberar geometrías, materiales y texturas previas
    constellationHullMeshesRef.current = [];
    constellationLabelSpritesRef.current = [];

    while (group.children.length > 0) {
      const child = group.children[0];
      if (child instanceof THREE.Sprite) {
        child.material.map?.dispose();
        child.material.dispose();
      } else if (
        child instanceof THREE.Mesh ||
        child instanceof THREE.Line ||
        child instanceof THREE.LineSegments
      ) {
        child.geometry.dispose();
        if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
        else child.material.dispose();
      }
      group.remove(child);
    }

    if (!constellationsEnabled || !constellationData || constellationData.clusters.length === 0) {
      group.visible = false;
      return;
    }

    group.visible = true;
    const isIsolated = activeConstellationId !== null;

    for (const cluster of constellationData.clusters) {
      const isThisActive = activeConstellationId === cluster.cluster_id;
      const threeColor = new THREE.Color(cluster.color);

      // 8a. Envolvente Convexa 3D/2D (Malla translúcida + aristas de contorno)
      if (showConstellationHulls) {
        if (cluster.hull_positions && cluster.hull_positions.length >= 9) {
          const hullPositions = new Float32Array(cluster.hull_positions.length);
          for (let i = 0; i < cluster.hull_positions.length; i += 3) {
            hullPositions[i] = cluster.hull_positions[i];
            hullPositions[i + 1] = cluster.hull_positions[i + 1];
            hullPositions[i + 2] = dimensions === 2 ? -0.15 : cluster.hull_positions[i + 2];
          }
          const hullGeom = new THREE.BufferGeometry();
          hullGeom.setAttribute("position", new THREE.BufferAttribute(hullPositions, 3));
          hullGeom.computeVertexNormals();

          const hullOpacity = isIsolated ? (isThisActive ? 0.14 : 0.015) : 0.065;
          const hullMat = new THREE.MeshBasicMaterial({
            color: threeColor,
            transparent: true,
            opacity: hullOpacity,
            depthWrite: false,
            side: THREE.DoubleSide,
          });
          const hullMesh = new THREE.Mesh(hullGeom, hullMat);
          hullMesh.userData = { clusterId: cluster.cluster_id };
          hullMesh.renderOrder = 1;
          group.add(hullMesh);
          constellationHullMeshesRef.current.push(hullMesh);
        }

        if (cluster.hull_edges && cluster.hull_edges.length >= 6) {
          const edgePositions = new Float32Array(cluster.hull_edges.length);
          for (let i = 0; i < cluster.hull_edges.length; i += 3) {
            edgePositions[i] = cluster.hull_edges[i];
            edgePositions[i + 1] = cluster.hull_edges[i + 1];
            edgePositions[i + 2] = dimensions === 2 ? -0.1 : cluster.hull_edges[i + 2];
          }
          const edgeGeom = new THREE.BufferGeometry();
          edgeGeom.setAttribute("position", new THREE.BufferAttribute(edgePositions, 3));

          const edgeOpacity = isIsolated ? (isThisActive ? 0.42 : 0.03) : 0.18;
          const edgeMat = new THREE.LineBasicMaterial({
            color: threeColor,
            transparent: true,
            opacity: edgeOpacity,
            depthWrite: false,
          });
          const edgeLines = new THREE.LineSegments(edgeGeom, edgeMat);
          edgeLines.renderOrder = 2;
          group.add(edgeLines);
        }
      }

      // 8b. Esqueleto Estelar Interno (Minimum Spanning Tree entre medoides)
      if (showConstellationMst && cluster.mst_segments && cluster.mst_segments.length >= 6) {
        const mstPositions = new Float32Array(cluster.mst_segments.length);
        for (let i = 0; i < cluster.mst_segments.length; i += 3) {
          mstPositions[i] = cluster.mst_segments[i];
          mstPositions[i + 1] = cluster.mst_segments[i + 1];
          mstPositions[i + 2] = dimensions === 2 ? 0.1 : cluster.mst_segments[i + 2];
        }
        const mstGeom = new THREE.BufferGeometry();
        mstGeom.setAttribute("position", new THREE.BufferAttribute(mstPositions, 3));

        const mstOpacity = isIsolated ? (isThisActive ? 0.92 : 0.06) : 0.62;
        const mstMat = new THREE.LineBasicMaterial({
          color: threeColor,
          transparent: true,
          opacity: mstOpacity,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
        });
        const mstLines = new THREE.LineSegments(mstGeom, mstMat);
        mstLines.renderOrder = 3;
        group.add(mstLines);
      }

      // 8c. Etiqueta 3D Flotante (Billboard Sprite en el centroide de la constelación)
      // Si la vista está centrada / aislada en una constelación, ocultar la etiqueta para despejar la vista de las canciones
      if (showConstellationLabels && !isIsolated) {
        const displayLabel = cluster.short_label || cluster.name;
        const shortName =
          displayLabel.length > 34 ? `${displayLabel.slice(0, 32)}…` : displayLabel;
        const labelSprite = createTextSprite(
          `✦ ${shortName} (${cluster.track_count.toLocaleString("es-ES")})`,
          {
            fontSize: isThisActive ? 25 : 22,
            color: "#f8fafc",
            bgColor: isThisActive ? "rgba(15, 23, 42, 0.94)" : "rgba(9, 14, 26, 0.86)",
            borderColor: cluster.color,
            scaleMultiplier: isThisActive ? 1.08 : 0.88,
          }
        );
        const [cx, cy, cz] = cluster.centroid;
        const baseZ = dimensions === 2 ? 1.5 : cz + 2.2;
        labelSprite.position.set(cx, cy, baseZ);
        labelSprite.renderOrder = 10;

        const baseScaleX = labelSprite.scale.x;
        const baseScaleY = labelSprite.scale.y;
        const aspect = baseScaleX / (baseScaleY || 1);
        labelSprite.userData = {
          clusterId: cluster.cluster_id,
          baseX: cx,
          baseY: cy,
          baseZ: baseZ,
          baseScaleX,
          baseScaleY,
          aspect,
        };

        if (constellationLabelsHoverOnlyRef.current && !isThisActive) {
          (labelSprite.material as THREE.SpriteMaterial).opacity = 0.0;
          labelSprite.scale.set(0.001, 0.001, 1);
          labelSprite.visible = false;
        }

        group.add(labelSprite);
        constellationLabelSpritesRef.current.push(labelSprite);
      }
    }
  }, [
    constellationsEnabled,
    constellationData,
    showConstellationHulls,
    showConstellationMst,
    showConstellationLabels,
    constellationLabelsHoverOnly,
    activeConstellationId,
    dimensions,
  ]);

  const resetCamera = () => {
    const controls = controlsRef.current;
    const perspCam = perspCameraRef.current;
    const orthoCam = orthoCameraRef.current;
    const container = containerRef.current;
    if (!controls || !perspCam || !orthoCam) return;

    const isOrtho = cameraProjection === "orthographic";
    const activeCam = isOrtho ? orthoCam : perspCam;

    if (dimensions === 2) {
      activeCam.position.set(0, 0, 110);
    } else {
      activeCam.position.set(22, 24, 102);
    }

    if (isOrtho && container) {
      const aspect = container.clientWidth / Math.max(1, container.clientHeight);
      const h = 110;
      orthoCam.left = (-h * aspect) / 2;
      orthoCam.right = (h * aspect) / 2;
      orthoCam.top = h / 2;
      orthoCam.bottom = -h / 2;
      orthoCam.zoom = 1;
      orthoCam.updateProjectionMatrix();
      if (!uniformsRef.current.uOrthoZoom) uniformsRef.current.uOrthoZoom = { value: 1.0 };
      uniformsRef.current.uOrthoZoom.value = 1.0;
    } else {
      perspCam.updateProjectionMatrix();
    }

    controls.target.set(0, 0, 0);
    controls.update();
  };

  useEffect(() => {
    const onGlobalReset = () => resetCamera();
    window.addEventListener("sonic-visualizer-reset-camera", onGlobalReset);
    return () => window.removeEventListener("sonic-visualizer-reset-camera", onGlobalReset);
  }, []);

  return (
    <div className="canvas-wrapper">
      <div ref={containerRef} className="webgl-container" />

      {/* HUD superior izquierdo con telemetría de GPU */}
      <div className="canvas-hud-top">
        <span className="hud-pill hud-pill-accent">
          {nodes.length.toLocaleString("es-ES")} pistas
        </span>
        <span className="hud-pill">{fps} FPS</span>
        {searchFilterActive && searchMatchingIds && searchMatchingIds.size > 0 && (
          <span className="hud-pill hud-pill-search" title="Aislamiento 3D activo: puntos no coincidentes atenuados">
            🔍 {searchMatchingIds.size.toLocaleString("es-ES")} Coincidentes
          </span>
        )}
        {onOpenSearch && (
          <button
            type="button"
            className="hud-btn hud-btn-search"
            onClick={onOpenSearch}
            title="Abrir buscador de canciones (Ctrl+K)"
          >
            <Search size={13} />
            <span>Buscar Pista</span>
          </button>
        )}
        <button type="button" className="hud-btn" onClick={resetCamera}>
          Centrar Cámara
        </button>

        {/* Controles de ejes graduados XYZ */}
        <button
          type="button"
          className="hud-btn"
          onClick={() => setAxesPosition((pos) => (pos === "border" ? "center" : "border"))}
          title="Alternar posición de los ejes en la escena entre Borde (marco perimetral) y Centro (origen 0,0,0)"
        >
          {axesPosition === "border" ? "📐 Ejes: Borde" : "🎯 Ejes: Centro"}
        </button>

        <button
          type="button"
          className={`hud-btn hud-btn-axis-ranges ${showAxisRangesHud ? "active" : ""}`}
          onClick={() => setShowAxisRangesHud((prev) => !prev)}
          title={showAxisRangesHud ? "Ocultar panel flotante de rangos de ejes" : "Mostrar panel flotante de rangos de ejes"}
        >
          📊 {showAxisRangesHud ? "Ocultar Rangos" : "Ver Rangos"}
        </button>

        {/* Botón de Constelaciones Sonoras (HDBSCAN / K-Means + LAION-CLAP) */}
        {onToggleConstellationPanel && (
          <button
            type="button"
            className={`hud-btn hud-btn-constellations ${
              constellationsEnabled || isConstellationPanelOpen ? "active" : ""
            }`}
            onClick={onToggleConstellationPanel}
            title="Abrir explorador de Constelaciones Sonoras (Clustering HDBSCAN / K-Means + Etiquetas 3D LAION-CLAP)"
          >
            <Sparkles size={13} />
            <span>
              Constelaciones
              {constellationsEnabled && constellationData
                ? ` (${constellationData.clusters.length})`
                : ""}
            </span>
          </button>
        )}

        {/* Botón de activación de la Esfera de Proximidad */}
        {selectedTrackId !== null && onToggleSphere && (
          <button
            type="button"
            className={`hud-btn hud-btn-sphere ${sphereActive ? "active" : ""}`}
            onClick={onToggleSphere}
            title="Activar esfera de aislamiento de vecindario sónico"
          >
            {sphereActive ? "🔴 Desactivar Esfera" : "🌐 Activar Esfera"}
          </button>
        )}
      </div>

      {/* Barra de control flotante de la Esfera cuando está activa */}
      {sphereActive && selectedTrackId !== null && (
        <div className="sphere-control-bar">
          <div className="sphere-mode-toggle">
            <span className="sphere-mode-label">Aislamiento:</span>
            <button
              type="button"
              className={`sphere-mode-btn ${sphereMode === "visual" ? "selected" : ""}`}
              onClick={() => onChangeSphereMode && onChangeSphereMode("visual")}
              title="Aislar puntos según su distancia 3D física en la pantalla"
            >
              Visual 3D
            </button>
            <button
              type="button"
              className={`sphere-mode-btn ${sphereMode === "acoustic" ? "selected" : ""}`}
              onClick={() => onChangeSphereMode && onChangeSphereMode("acoustic")}
              title="Aislar puntos según su similitud acústica absoluta (SAA) en el espacio multidimensional real"
            >
              SAA (Acústica)
            </button>
          </div>

          {sphereMode === "visual" ? (
            <div className="sphere-slider-group">
              <label htmlFor="sphere-radius-slider">
                Radio 3D: <strong>{sphereRadius.toFixed(1)} u</strong>
              </label>
              <input
                id="sphere-radius-slider"
                type="range"
                min="4"
                max="55"
                step="0.5"
                value={sphereRadius}
                onChange={(e) => onChangeSphereRadius && onChangeSphereRadius(parseFloat(e.target.value))}
              />
            </div>
          ) : (
            <div className="sphere-slider-group">
              <label htmlFor="sphere-acoustic-slider">
                Tolerancia SAA: <strong>Top {Math.round((1 - acousticThreshold) * 100)}% parecidas</strong>
              </label>
              <input
                id="sphere-acoustic-slider"
                type="range"
                min="0.05"
                max="0.85"
                step="0.02"
                value={acousticThreshold}
                onChange={(e) => onChangeAcousticThreshold && onChangeAcousticThreshold(parseFloat(e.target.value))}
              />
            </div>
          )}
        </div>
      )}

      {/* HUD flotante colapsable / ocultable de Rangos de Ejes */}
      {showAxisRangesHud && (
        <div className="axis-ranges-hud-card">
          <div className="axis-ranges-card-header">
            <div className="axis-ranges-card-title">
              <Compass size={14} />
              <span>Rangos Numéricos de Ejes</span>
            </div>
            <div className="axis-ranges-card-actions">
              <button
                type="button"
                className="axis-pos-toggle-btn"
                onClick={() => setAxesPosition((pos) => (pos === "border" ? "center" : "border"))}
                title="Cambiar posición de los ejes entre Borde (marco exterior) y Centro (origen 0,0,0)"
              >
                {axesPosition === "border" ? "📐 Borde" : "🎯 Centro"}
              </button>
              <button
                type="button"
                className="axis-ranges-close-btn"
                onClick={() => setShowAxisRangesHud(false)}
                title="Ocultar este panel (puedes volver a abrirlo desde el botón 'Ver Rangos' arriba)"
              >
                ✕
              </button>
            </div>
          </div>

          <div className="axis-ranges-list">
            {/* Eje X */}
            <div className="axis-range-row">
              <div className="axis-range-header-line">
                <span className="axis-badge axis-badge-x">Eje X</span>
                <span className="axis-metric-title">{rangeX.name}</span>
              </div>
              <div className="axis-range-numbers">
                <div className="axis-num-box">
                  <span className="axis-num-label">Mín (-45)</span>
                  <span className="axis-num-val">{rangeX.minFormatted}</span>
                </div>
                <div className="axis-num-divider">────</div>
                <div className="axis-num-box">
                  <span className="axis-num-label">Centro (0)</span>
                  <span className="axis-num-val">{rangeX.centerFormatted}</span>
                </div>
                <div className="axis-num-divider">────</div>
                <div className="axis-num-box">
                  <span className="axis-num-label">Máx (+45)</span>
                  <span className="axis-num-val">{rangeX.maxFormatted}</span>
                </div>
              </div>
              <div className="axis-note-tag">{rangeX.scalingNote}</div>
            </div>

            {/* Eje Y */}
            <div className="axis-range-row">
              <div className="axis-range-header-line">
                <span className="axis-badge axis-badge-y">Eje Y</span>
                <span className="axis-metric-title">{rangeY.name}</span>
              </div>
              <div className="axis-range-numbers">
                <div className="axis-num-box">
                  <span className="axis-num-label">Mín (-45)</span>
                  <span className="axis-num-val">{rangeY.minFormatted}</span>
                </div>
                <div className="axis-num-divider">────</div>
                <div className="axis-num-box">
                  <span className="axis-num-label">Centro (0)</span>
                  <span className="axis-num-val">{rangeY.centerFormatted}</span>
                </div>
                <div className="axis-num-divider">────</div>
                <div className="axis-num-box">
                  <span className="axis-num-label">Máx (+45)</span>
                  <span className="axis-num-val">{rangeY.maxFormatted}</span>
                </div>
              </div>
              <div className="axis-note-tag">{rangeY.scalingNote}</div>
            </div>

            {/* Eje Z (solo visible en 3D) */}
            {dimensions === 3 && (
              <div className="axis-range-row">
                <div className="axis-range-header-line">
                  <span className="axis-badge axis-badge-z">Eje Z</span>
                  <span className="axis-metric-title">{rangeZ.name}</span>
                </div>
                <div className="axis-range-numbers">
                  <div className="axis-num-box">
                    <span className="axis-num-label">Mín (-45)</span>
                    <span className="axis-num-val">{rangeZ.minFormatted}</span>
                  </div>
                  <div className="axis-num-divider">────</div>
                  <div className="axis-num-box">
                    <span className="axis-num-label">Centro (0)</span>
                    <span className="axis-num-val">{rangeZ.centerFormatted}</span>
                  </div>
                  <div className="axis-num-divider">────</div>
                  <div className="axis-num-box">
                    <span className="axis-num-label">Máx (+45)</span>
                    <span className="axis-num-val">{rangeZ.maxFormatted}</span>
                  </div>
                </div>
                <div className="axis-note-tag">{rangeZ.scalingNote}</div>
              </div>
            )}

            {/* Eje 4: Color (4ª Dimensión) */}
            <div className="axis-range-row">
              <div className="axis-range-header-line">
                <span className="axis-badge axis-badge-4">Eje 4</span>
                <span className="axis-metric-title">{range4.name}</span>
              </div>
              <div
                className="axis-colorbar-strip"
                style={{ background: getColormapCssGradient(colormap) }}
                title={`Gradiente de Color 4D: ${colormap}`}
              />
              <div className="axis-range-numbers">
                <div className="axis-num-box">
                  <span className="axis-num-label">Mín (0%)</span>
                  <span className="axis-num-val">{range4.minFormatted}</span>
                </div>
                <div className="axis-num-divider">────</div>
                <div className="axis-num-box">
                  <span className="axis-num-label">Centro (50%)</span>
                  <span className="axis-num-val">{range4.centerFormatted}</span>
                </div>
                <div className="axis-num-divider">────</div>
                <div className="axis-num-box">
                  <span className="axis-num-label">Máx (100%)</span>
                  <span className="axis-num-val">{range4.maxFormatted}</span>
                </div>
              </div>
              <div className="axis-note-tag">
                {range4.scalingNote} · Mapa {colormap}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Panel flotante de Constelaciones Sonoras */}
      {constellationPanelNode}

      {/* Tooltip flotante al pasar el ratón por encima de un punto */}
      {hoveredNode && (
        <div className="canvas-hover-card">
          <div className="hover-title">{hoveredNode.title}</div>
          <div className="hover-sub">
            {hoveredNode.artist} · <span className="badge-fmt">{hoveredNode.format}</span>
          </div>
          <div className="hover-metrics">
            <span>
              <strong>{getMetricLabel(resolvedColorMetric)}:</strong>{" "}
              {formatMetricValue(
                hoveredNode.metrics?.[resolvedColorMetric] ??
                  (resolvedColorMetric === "user_play_count"
                    ? hoveredNode.user_play_count ?? 0
                    : resolvedColorMetric === "user_rating"
                    ? hoveredNode.user_rating ?? 0
                    : resolvedColorMetric === "year"
                    ? hoveredNode.year ?? 0
                    : 0),
                resolvedColorMetric
              )}
            </span>
            <span>
              <strong>Género:</strong> {hoveredNode.genre}
            </span>
          </div>
          <div className="hover-hint">Haz clic para fijar e inspeccionar todas las métricas</div>
        </div>
      )}
    </div>
  );
});
PointCloudCanvas.displayName = "PointCloudCanvas";

