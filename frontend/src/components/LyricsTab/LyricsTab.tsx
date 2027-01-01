import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDownWideNarrow,
  ArrowUpNarrowWide,
  BookOpen,
  Brain,
  Calendar,
  Check,
  ChevronDown,
  ChevronUp,
  Clock,
  Disc,
  Edit3,
  FileText,
  Filter,
  History,
  Loader2,
  MessageSquare,
  Pause,
  Play,
  Plus,
  Quote,
  RefreshCw,
  RotateCcw,
  Search,
  Send,
  Settings2,
  Sparkles,
  Square,
  Star,
  Tag,
  Trash2,
  X,
} from "lucide-react";
import { apiClient } from "../../api/client";
import { formatLyricsSourceLabel, stripLrcTimestamps } from "../../utils/lyrics";
import {
  LlmEndpointPreset,
  LlmServerHostContext,
  formatLlmEndpointBadge,
  isSameLlmEndpoint,
  loadSavedLlmEndpoints,
  normalizeLlmEndpointUrl,
  removeCustomLlmEndpoint,
  saveCustomLlmEndpoint,
} from "../../utils/llmEndpoints";
import { CANONICAL_MACRO_GENRES, MACRO_GENRE_COLOR_BY_ID } from "../../utils/macroGenres";
import { usePolling } from "../../hooks/usePolling";
import { ManualLyricsEditor } from "../common/ManualLyricsEditor";
import { ChatTurnUI, useChatContext } from "../../context/ChatContext";
import { usePlayerState } from "../../context/PlayerContext";
import { ChatSessionsDrawer } from "./ChatSessionsDrawer";
import { PlexStarRating } from "../common/PlexStarRating";
import { TrackArtwork } from "../common/TrackArtwork";
import { TrackAudioPlayer } from "../VisualizerTab/TrackAudioPlayer";
import { AlbumInspectorModal } from "./AlbumInspectorModal";
import { MacroThemesShowcase } from "./MacroThemesShowcase";
import {
  BackdropArt,
  ValenceMeter,
  getMacroThemeCssVars,
  hexToRgba,
  resolveMacroThemeColor,
} from "./macroThemeVisuals";
import "./LyricsTabSoulTheme.css";
import {
  AlbumLyricsLLMStatusResponse,
  CANONICAL_LYRIC_THEMES,
  LyricAlbumProfileItem,
  LyricsCaptureStatusResponse,
  LyricsChatMatchedTrack,
  LyricsChatMessage,
  LyricsChatResponse,
  LyricsDatabaseOverviewResponse,
  LyricsDatabaseTrackItem,
  LyricsLLMStatusResponse,
  LyricsMacroThemeStat,
  LyricsSettingsResponse,
  LyricsTopicClusterItem,
  LyricsTrackSortBy,
  LyricsAlbumSortBy,
  SettingsSectionId,
  SortDirection,
  TrackLyricsDetailResponse,
} from "../../types";

interface LyricsTabProps {
  externalChatPrompt?: { prompt: string; nonce: number } | null;
  onNavigateToSettings?: (section?: SettingsSectionId) => void;
}

interface InspectTrackSummary {
  id: number;
  title: string;
  artist: string;
  genre?: string;
  macro_genre_id?: number;
  macro_genre?: string;
  clean_subgenres?: string[];
  source?: string;
  language?: string;
  user_rating?: number;
  duration_sec?: number;
  macro_theme_id?: number | null;
  macro_theme_name?: string | null;
  macro_theme_color?: string | null;
}

const LLM_SPEED_STORAGE_KEY = "lyrics_llm_avg_query_sec_v1";
const EXPLORER_PAGE_SIZE = 60;

const INITIAL_MACRO_THEME_FALLBACKS: LyricsMacroThemeStat[] = CANONICAL_LYRIC_THEMES.map((t) => ({
  ...t,
  track_count: 0,
  avg_valence: 0,
  avg_poetic_density: 0,
  top_topics: [],
}));

const TRACK_SORT_OPTIONS: Array<{
  value: LyricsTrackSortBy;
  label: string;
  defaultDir: SortDirection;
}> = [
  { value: "plays", label: "Orden: Veces escuchadas", defaultDir: "desc" },
  { value: "rating", label: "Orden: Estrellas en Plex", defaultDir: "desc" },
  { value: "macro_theme", label: "Orden: Tema (Macro-Tema)", defaultDir: "asc" },
  { value: "sub_topic", label: "Orden: Sub-tema principal", defaultDir: "asc" },
  { value: "last_played", label: "Orden: Última escucha", defaultDir: "desc" },
  { value: "file_added", label: "Orden: Fecha de añadido", defaultDir: "desc" },
  { value: "valence", label: "Orden: Valencia lírica", defaultDir: "desc" },
  { value: "poetic_density", label: "Orden: Densidad poética", defaultDir: "desc" },
  { value: "bpm", label: "Orden: BPM (tempo)", defaultDir: "desc" },
  { value: "year", label: "Orden: Año", defaultDir: "desc" },
  { value: "duration", label: "Orden: Duración", defaultDir: "desc" },
  { value: "artist", label: "Orden: Artista", defaultDir: "asc" },
  { value: "title", label: "Orden: Título", defaultDir: "asc" },
];

const ALBUM_SORT_OPTIONS: Array<{
  value: LyricsAlbumSortBy;
  label: string;
  defaultDir: SortDirection;
}> = [
  { value: "plays", label: "Orden: Veces escuchadas (suma)", defaultDir: "desc" },
  { value: "rating", label: "Orden: Estrellas en Plex (media)", defaultDir: "desc" },
  { value: "macro_theme", label: "Orden: Tema (Macro-Tema)", defaultDir: "asc" },
  { value: "sub_topic", label: "Orden: Sub-tema principal", defaultDir: "asc" },
  { value: "cohesion", label: "Orden: Cohesión conceptual", defaultDir: "desc" },
  { value: "valence", label: "Orden: Valencia lírica", defaultDir: "desc" },
  { value: "listen_coverage", label: "Orden: Cobertura de escucha (%)", defaultDir: "desc" },
  { value: "last_played", label: "Orden: Última escucha", defaultDir: "desc" },
  { value: "file_added", label: "Orden: Fecha de añadido", defaultDir: "desc" },
  { value: "track_count", label: "Orden: Nº de pistas", defaultDir: "desc" },
  { value: "year", label: "Orden: Año", defaultDir: "desc" },
  { value: "artist", label: "Orden: Artista", defaultDir: "asc" },
  { value: "title", label: "Orden: Título del álbum", defaultDir: "asc" },
];

function parseNonNegInt(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const num = Number(trimmed);
  if (!Number.isFinite(num) || num < 0) return null;
  return Math.floor(num);
}

/** Reduce o ajusta la saturación HSL de un color hexadecimal manteniendo su matiz y luminancia. */
function desaturateHex(hex: string, factor: number): string {
  const clean = (hex || "").trim().replace("#", "");
  let full = clean;
  if (/^[0-9a-fA-F]{3}$/.test(clean)) {
    full = `${clean[0]}${clean[0]}${clean[1]}${clean[1]}${clean[2]}${clean[2]}`;
  }
  if (!/^[0-9a-fA-F]{6}$/.test(full)) {
    return hex;
  }
  const r = parseInt(full.slice(0, 2), 16) / 255;
  const g = parseInt(full.slice(2, 4), 16) / 255;
  const b = parseInt(full.slice(4, 6), 16) / 255;

  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  let h = 0;
  let s = 0;
  const l = (max + min) / 2;

  if (max !== min) {
    const d = max - min;
    s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
    switch (max) {
      case r:
        h = (g - b) / d + (g < b ? 6 : 0);
        break;
      case g:
        h = (b - r) / d + 2;
        break;
      default:
        h = (r - g) / d + 4;
        break;
    }
    h /= 6;
  }

  const nextS = Math.max(0, Math.min(1, s * Math.max(0, Math.min(1, factor))));

  const hue2rgb = (p: number, q: number, t: number): number => {
    let nt = t;
    if (nt < 0) nt += 1;
    if (nt > 1) nt -= 1;
    if (nt < 1 / 6) return p + (q - p) * 6 * nt;
    if (nt < 1 / 2) return q;
    if (nt < 2 / 3) return p + (q - p) * (2 / 3 - nt) * 6;
    return p;
  };

  let outR: number;
  let outG: number;
  let outB: number;
  if (nextS === 0) {
    outR = outG = outB = l;
  } else {
    const q = l < 0.5 ? l * (1 + nextS) : l + nextS - l * nextS;
    const p = 2 * l - q;
    outR = hue2rgb(p, q, h + 1 / 3);
    outG = hue2rgb(p, q, h);
    outB = hue2rgb(p, q, h - 1 / 3);
  }

  const toHex = (v: number) =>
    Math.round(Math.max(0, Math.min(255, v * 255)))
      .toString(16)
      .padStart(2, "0");

  return `#${toHex(outR)}${toHex(outG)}${toHex(outB)}`;
}

function normalizeYmdInput(raw: string): string | null {
  const trimmed = raw.trim();
  if (!/^\d{4}-\d{2}-\d{2}$/.test(trimmed)) return null;
  return trimmed;
}

function getDateDaysAgoYmd(days: number): string {
  const d = new Date();
  d.setDate(d.getDate() - days);
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function formatCompactYmd(ymd: string): string {
  const parts = ymd.split("-");
  if (parts.length !== 3) return ymd;
  return `${parts[2]}/${parts[1]}/${parts[0].slice(2)}`;
}

function dedupeAppendById<T extends { id: number }>(prev: T[], incoming: T[]): T[] {
  if (incoming.length === 0) return prev;
  const seen = new Set(prev.map((item) => item.id));
  const fresh = incoming.filter((item) => !seen.has(item.id));
  return fresh.length > 0 ? [...prev, ...fresh] : prev;
}

function isNearListBottom(el: HTMLElement, thresholdPx: number = 320): boolean {
  return el.scrollHeight - el.scrollTop - el.clientHeight <= thresholdPx;
}

interface ExplorerInitialFetchOptions<T extends { id: number }> {
  reqIdRef: React.MutableRefObject<number>;
  abortRef: React.MutableRefObject<AbortController | null>;
  moreAbortRef: React.MutableRefObject<AbortController | null>;
  loadingMoreRef: React.MutableRefObject<boolean>;
  offsetRef: React.MutableRefObject<number>;
  listRef: React.MutableRefObject<HTMLDivElement | null>;
  isMountedRef: React.MutableRefObject<boolean>;
  setLoading: React.Dispatch<React.SetStateAction<boolean>>;
  setLoadingMore: React.Dispatch<React.SetStateAction<boolean>>;
  setItems: React.Dispatch<React.SetStateAction<T[]>>;
  setTotal: React.Dispatch<React.SetStateAction<number>>;
  setHasMore: React.Dispatch<React.SetStateAction<boolean>>;
  fetchPage: (offset: number, signal: AbortSignal) => Promise<{ items: T[]; total: number }>;
  errorLabel: string;
}

/** Reinicia la paginación y carga el primer lote de resultados del explorador. */
async function fetchInitialExplorerBatch<T extends { id: number }>(
  opts: ExplorerInitialFetchOptions<T>
): Promise<void> {
  const reqId = ++opts.reqIdRef.current;
  if (opts.abortRef.current) {
    opts.abortRef.current.abort();
  }
  if (opts.moreAbortRef.current) {
    opts.moreAbortRef.current.abort();
    opts.moreAbortRef.current = null;
  }
  opts.loadingMoreRef.current = false;
  opts.setLoadingMore(false);
  opts.offsetRef.current = 0;

  const controller = new AbortController();
  opts.abortRef.current = controller;
  try {
    opts.setLoading(true);
    const res = await opts.fetchPage(0, controller.signal);
    if (reqId !== opts.reqIdRef.current || !opts.isMountedRef.current) return;
    opts.setItems(res.items);
    opts.setTotal(res.total);
    opts.offsetRef.current = res.items.length;
    opts.setHasMore(res.items.length > 0 && res.items.length < res.total);
    if (opts.listRef.current) {
      opts.listRef.current.scrollTop = 0;
    }
  } catch (err) {
    if (reqId !== opts.reqIdRef.current) return;
    if (err instanceof DOMException && err.name === "AbortError") return;
    console.error(opts.errorLabel, err);
  } finally {
    if (reqId === opts.reqIdRef.current && opts.isMountedRef.current) {
      opts.setLoading(false);
    }
  }
}

interface ExplorerNextFetchOptions<T extends { id: number }> {
  loading: boolean;
  hasMore: boolean;
  reqIdRef: React.MutableRefObject<number>;
  moreAbortRef: React.MutableRefObject<AbortController | null>;
  loadingMoreRef: React.MutableRefObject<boolean>;
  offsetRef: React.MutableRefObject<number>;
  isMountedRef: React.MutableRefObject<boolean>;
  setLoadingMore: React.Dispatch<React.SetStateAction<boolean>>;
  setItems: React.Dispatch<React.SetStateAction<T[]>>;
  setTotal: React.Dispatch<React.SetStateAction<number>>;
  setHasMore: React.Dispatch<React.SetStateAction<boolean>>;
  fetchPage: (offset: number, signal: AbortSignal) => Promise<{ items: T[]; total: number }>;
  errorLabel: string;
}

/** Carga el siguiente lote de resultados del explorador evitando duplicados y solapamientos. */
async function fetchNextExplorerBatch<T extends { id: number }>(
  opts: ExplorerNextFetchOptions<T>
): Promise<void> {
  if (opts.loading || opts.loadingMoreRef.current || !opts.hasMore) return;
  const reqId = opts.reqIdRef.current;
  const nextOffset = opts.offsetRef.current;
  opts.loadingMoreRef.current = true;
  opts.setLoadingMore(true);
  const controller = new AbortController();
  opts.moreAbortRef.current = controller;
  try {
    const res = await opts.fetchPage(nextOffset, controller.signal);
    if (reqId !== opts.reqIdRef.current || !opts.isMountedRef.current) return;
    const newOffset = nextOffset + res.items.length;
    opts.offsetRef.current = newOffset;
    opts.setItems((prev) => dedupeAppendById(prev, res.items));
    opts.setTotal(res.total);
    opts.setHasMore(res.items.length > 0 && newOffset < res.total);
  } catch (err) {
    if (reqId !== opts.reqIdRef.current) return;
    if (err instanceof DOMException && err.name === "AbortError") return;
    console.error(opts.errorLabel, err);
  } finally {
    if (
      reqId === opts.reqIdRef.current &&
      opts.moreAbortRef.current === controller
    ) {
      opts.moreAbortRef.current = null;
      opts.loadingMoreRef.current = false;
      if (opts.isMountedRef.current) {
        opts.setLoadingMore(false);
      }
    }
  }
}

function formatTrackDuration(sec?: number | null): string {
  if (sec === undefined || sec === null || !Number.isFinite(sec) || sec <= 0) return "";
  const totalSec = Math.round(sec);
  const mins = Math.floor(totalSec / 60);
  const remSec = totalSec % 60;
  return `${mins}:${String(remSec).padStart(2, "0")}`;
}

function formatShortDate(iso?: string | null): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString("es-ES", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

function formatDurationCompact(sec?: number | null): string {
  if (sec === undefined || sec === null || !Number.isFinite(sec) || sec < 0) return "--";
  if (sec < 1) return `${Math.round(sec * 1000)}ms`;
  if (sec < 60) return `${Math.round(sec)}s`;
  const mins = Math.floor(sec / 60);
  const remSec = Math.round(sec % 60);
  if (mins < 60) {
    return remSec > 0 && mins < 10 ? `${mins}m ${remSec}s` : `${mins} min`;
  }
  const hours = Math.floor(mins / 60);
  const remMin = mins % 60;
  return remMin > 0 ? `${hours}h ${remMin}m` : `${hours}h`;
}

function formatQuerySpeed(sec?: number | null, unit: string = "consulta"): string {
  if (sec === undefined || sec === null || !Number.isFinite(sec) || sec <= 0) return "";
  if (sec < 0.01) return `~${Math.max(1, Math.round(sec * 1000))}ms/${unit}`;
  if (sec < 0.1) return `~${sec.toFixed(2)}s/${unit}`;
  return `~${sec.toFixed(1)}s/${unit}`;
}

function renderPhaseTimingMeta(opts: {
  isRunning?: boolean;
  phase?: string;
  processed?: number;
  total?: number;
  avgQuerySeconds?: number | null;
  fallbackAvgSeconds?: number | null;
  etaSeconds?: number | null;
  elapsedSeconds?: number | null;
  queriesCompleted?: number;
  unitLabel: string;
}): React.ReactNode {
  const effectiveAvg =
    opts.avgQuerySeconds != null && opts.avgQuerySeconds > 0
      ? opts.avgQuerySeconds
      : opts.isRunning
        ? opts.fallbackAvgSeconds
        : null;
  const speedText = formatQuerySpeed(effectiveAvg, opts.unitLabel);

  let statusNode: React.ReactNode = null;
  if (opts.isRunning) {
    const remainingItems = Math.max(0, (opts.total ?? 0) - (opts.processed ?? 0));
    const effectiveEta =
      opts.etaSeconds != null && opts.etaSeconds > 0
        ? opts.etaSeconds
        : effectiveAvg != null && effectiveAvg > 0 && remainingItems > 0
          ? remainingItems * effectiveAvg
          : null;

    if (opts.phase === "clustering") {
      statusNode = <> · Agrupando sub-temas...</>;
    } else if (effectiveEta != null && effectiveEta > 0) {
      statusNode = (
        <>
          {" "}
          · Restante: <strong>~{formatDurationCompact(effectiveEta)}</strong>
        </>
      );
    } else if ((opts.queriesCompleted ?? 0) === 0) {
      statusNode = <> · Calculando ETA...</>;
    }
  } else if ((opts.elapsedSeconds ?? 0) > 0) {
    statusNode = (
      <>
        {" "}
        · Duración: <strong>{formatDurationCompact(opts.elapsedSeconds)}</strong>
      </>
    );
  }

  return (
    <>
      {speedText ? <> · {speedText}</> : null}
      {statusNode}
    </>
  );
}

function readStoredQuerySpeed(key: string): number | null {
  try {
    const raw = localStorage.getItem(LLM_SPEED_STORAGE_KEY);
    if (!raw) return null;
    const map = JSON.parse(raw) as Record<string, number>;
    const val = map[key];
    return typeof val === "number" && Number.isFinite(val) && val > 0 ? val : null;
  } catch {
    return null;
  }
}

function writeStoredQuerySpeed(key: string, avgSec: number): void {
  try {
    const raw = localStorage.getItem(LLM_SPEED_STORAGE_KEY);
    const map = raw ? (JSON.parse(raw) as Record<string, number>) : {};
    map[key] = Number(avgSec.toFixed(3));
    localStorage.setItem(LLM_SPEED_STORAGE_KEY, JSON.stringify(map));
  } catch {
    // ignorar errores de almacenamiento
  }
}

const FALLBACK_QUICK_PROMPTS = [
  "¿De qué temas principales hablan las canciones de la biblioteca?",
  "Canciones con letra de desamor o melancolía pero ritmo rápido (>115 BPM)",
  "Pistas sobre rebeldía, crítica social o ansia de libertad",
  "Letras introspectivas o sobre naturaleza y cosmos con alta densidad poética",
  "Canciones lentas (<98 BPM) en tonalidad menor con temática nostálgica",
  "¿Qué pistas tienen mayor contraste entre alta energía acústica y letras oscuras?",
];

function resolveSelectedModel(
  modelName: string | undefined,
  available: string[] | undefined,
  fallback = "qwen2.5:7b-instruct"
): string {
  const list = Array.isArray(available) ? available : [];
  const candidate = (modelName || "").trim() || fallback;
  if (list.length > 0 && !list.includes(candidate)) {
    return list[0] || candidate;
  }
  return candidate;
}

function renderModelSelectOptions(
  available: string[] | undefined,
  currentModel: string,
  emptyLabel?: string
): React.ReactNode {
  const list = Array.isArray(available) ? available : [];
  const trimmed = (currentModel || "").trim();
  if (list.length === 0) {
    return emptyLabel ? <option value="">{emptyLabel}</option> : null;
  }
  return (
    <>
      {!list.includes(currentModel) && trimmed && (
        <option value={currentModel}>{currentModel}</option>
      )}
      {list.map((m) => (
        <option key={m} value={m}>
          {m}
        </option>
      ))}
    </>
  );
}

function renderStreamableText(text: string, animateWords: boolean): React.ReactNode {
  if (!animateWords || !text) return text;
  const tokens = text.split(/(\S+\s*)/g).filter(Boolean);
  return tokens.map((tok, wIdx) => (
    <span key={wIdx} className="rag-stream-word">
      {tok}
    </span>
  ));
}

function renderInlineMarkdown(line: string, animateWords = false): React.ReactNode[] {
  // Si durante el streaming hay un ** abierto al final sin cerrar, cerrarlo provisionalmente para evitar saltos de ancho
  let normalizedLine = line;
  if (animateWords) {
    const boldMarkers = (normalizedLine.match(/\*\*/g) || []).length;
    if (boldMarkers % 2 === 1) {
      normalizedLine += "**";
    }
  }
  // Formateo inline ligero para **negrita** (permitiendo * internos), *cursiva* y `código`
  const parts = normalizedLine.split(/(\*\*(?:(?!\*\*).)+\*\*|\*[^*\s][^*]*\*|`[^`]+`)/g);
  return parts.map((p, idx) => {
    if (!p) return null;
    if (p.startsWith("**") && p.endsWith("**") && p.length > 4) {
      return <strong key={idx}>{renderStreamableText(p.slice(2, -2), animateWords)}</strong>;
    }
    if (p.startsWith("*") && p.endsWith("*") && p.length > 2) {
      return <em key={idx}>{renderStreamableText(p.slice(1, -1), animateWords)}</em>;
    }
    if (p.startsWith("`") && p.endsWith("`") && p.length > 2) {
      return <code key={idx}>{renderStreamableText(p.slice(1, -1), animateWords)}</code>;
    }
    // Solo limpiar marcadores '**' huérfanos durante streaming, preservando '*' literales (p. ej. títulos censurados).
    const clean = animateWords ? p.replace(/\*\*/g, "") : p;
    return <React.Fragment key={idx}>{renderStreamableText(clean, animateWords)}</React.Fragment>;
  });
}

function parseTableRow(line: string): string[] {
  const stripped = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return stripped.split("|").map((cell) => cell.trim());
}

function isMarkdownTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.startsWith("|") || !trimmed.includes("-")) return false;
  const cells = parseTableRow(trimmed);
  return cells.length > 0 && cells.every((c) => /^:?-{2,}:?$/.test(c));
}

function renderFormattedText(text: string, isStreaming = false): React.ReactNode {
  const lines = text.split("\n");
  const lastIdx = lines.length - 1;
  const nodes: React.ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      nodes.push(<div key={`sp-${i}`} className="rag-spacer" />);
      i += 1;
      continue;
    }

    // Bloque de tabla Markdown
    if (trimmed.startsWith("|") && trimmed.endsWith("|") && trimmed.length > 2) {
      const tableLines: string[] = [];
      let j = i;
      while (j < lines.length) {
        const cur = lines[j].trim();
        const isClosedRow = cur.startsWith("|") && cur.endsWith("|");
        const isStreamingPartialRow =
          isStreaming &&
          tableLines.length >= 2 &&
          isMarkdownTableSeparator(tableLines[1]) &&
          cur.startsWith("|");
        if (!isClosedRow && !isStreamingPartialRow) break;
        tableLines.push(cur);
        j += 1;
        if (!isClosedRow) break;
      }

      if (tableLines.length >= 2 && isMarkdownTableSeparator(tableLines[1])) {
        const headers = parseTableRow(tableLines[0]);
        const bodyRows = tableLines.slice(2).map(parseTableRow);
        nodes.push(
          <div key={`tbl-${i}`} className="rag-table-wrap">
            <table className="rag-table">
              <thead>
                <tr>
                  {headers.map((h, hIdx) => (
                    <th key={hIdx}>{renderInlineMarkdown(h)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {bodyRows.map((row, rIdx) => (
                  <tr key={rIdx}>
                    {headers.map((_h, cIdx) => (
                      <td key={cIdx}>{renderInlineMarkdown(row[cIdx] ?? "")}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
        i = j;
        continue;
      }
    }

    if (/^[-*_]{3,}$/.test(trimmed)) {
      nodes.push(<hr key={`hr-${i}`} className="rag-hr" />);
      i += 1;
      continue;
    }

    const heading = trimmed.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const content = renderInlineMarkdown(
        heading[2].replace(/^\*\*(.*)\*\*$/, "$1"),
        isStreaming && i === lastIdx
      );
      nodes.push(
        heading[1].length >= 3 ? (
          <h5 key={`h-${i}`} className="rag-heading">
            {content}
          </h5>
        ) : (
          <h4 key={`h-${i}`} className="rag-heading">
            {content}
          </h4>
        )
      );
      i += 1;
      continue;
    }

    // Viñetas: "- ", "* ", "• " y listas numeradas "1. "
    const bullet = line.match(/^(\s*)(?:[-*•]|\d+[.)])\s+(.*)$/);
    if (bullet) {
      const depth = Math.min(3, Math.floor(bullet[1].replace(/\t/g, "  ").length / 2));
      const numbered = /^\s*\d+[.)]/.test(line);
      const marker = numbered ? line.trim().match(/^\d+[.)]/)![0] : "•";
      nodes.push(
        <p
          key={`b-${i}`}
          className="rag-line"
          style={{ paddingLeft: `${0.9 + depth * 1.1}em`, textIndent: "-0.9em" }}
        >
          <span style={{ opacity: 0.7, marginRight: "0.4em" }}>{marker}</span>
          {renderInlineMarkdown(bullet[2], isStreaming && i === lastIdx)}
        </p>
      );
      i += 1;
      continue;
    }

    if (trimmed.startsWith("> ")) {
      nodes.push(
        <blockquote key={`bq-${i}`} className="rag-blockquote">
          {renderInlineMarkdown(trimmed.slice(2), isStreaming && i === lastIdx)}
        </blockquote>
      );
      i += 1;
      continue;
    }

    nodes.push(
      <p key={`p-${i}`} className="rag-line">
        {renderInlineMarkdown(line, isStreaming && i === lastIdx)}
      </p>
    );
    i += 1;
  }

  return nodes;
}

/** Construye props accesibles para abrir el inspector al pulsar una tarjeta de canción. */
function createTrackCardTriggerProps(
  trackTitle: string,
  onActivate: () => void
): Pick<
  React.HTMLAttributes<HTMLDivElement>,
  "role" | "tabIndex" | "aria-label" | "onClick" | "onKeyDown"
> {
  return {
    role: "button",
    tabIndex: 0,
    "aria-label": `Abrir letra completa y análisis de ${trackTitle}`,
    onClick: () => {
      if (window.getSelection()?.toString()) return;
      onActivate();
    },
    onKeyDown: (e) => {
      if (e.target !== e.currentTarget) return;
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        onActivate();
      }
    },
  };
}

interface ChatTurnBubbleProps {
  turn: ChatTurnUI;
  isExpanded: boolean;
  onToggleExpanded: (turnId: string, nextExpanded: boolean) => void;
  onOpenInspect: (track: LyricsChatMatchedTrack) => void;
  onRateTrack: (trackId: number, newRating: number) => void;
}

function formatRetrievalStep(step: string): string {
  const s = String(step || "");
  if (s.includes("resolve_library_entities")) return `🏷️ ${s}`;
  if (s.includes("search_tracks_hybrid") && s.includes("Reranker")) return `🎯 ${s}`;
  if (s.includes("search_tracks_hybrid")) return `🔍 ${s}`;
  if (s.includes("get_entity_profile_and_stats")) return `📊 ${s}`;
  if (s.includes("find_similar_or_contrasting_music")) return `🧭 ${s}`;
  if (s.includes("compare_library_entities")) return `⚖️ ${s}`;
  if (s.includes("get_full_track_lyrics")) return `📖 ${s}`;
  if (s.includes("Síntesis final") || s.includes("Síntesis consolidada")) return `✨ ${s}`;
  return s;
}

function renderGenreTaxonomyBadge(
  macroGenreId?: number,
  macroGenre?: string,
  cleanSubgenres?: string[],
  rawGenre?: string
): React.ReactNode {
  const mgId = macroGenreId ?? 0;
  const mgName = (macroGenre || "").trim();
  const subs = (cleanSubgenres || []).filter((s) => Boolean(s && s.trim()));
  if (mgId > 0 && mgName) {
    const color = MACRO_GENRE_COLOR_BY_ID[mgId] || "#a855f7";
    const subText = subs.length > 0 ? ` · ${subs[0]}` : "";
    const rawTrim = (rawGenre || "").trim();
    const tooltipParts = [`Macro-género: ${mgName}`];
    if (subs.length > 0) tooltipParts.push(`Subgéneros: ${subs.join(" · ")}`);
    if (rawTrim && rawTrim.toLowerCase() !== mgName.toLowerCase()) {
      tooltipParts.push(`Tag original: ${rawTrim}`);
    }
    return (
      <span
        className="ltr-badge genre"
        style={{
          border: `1px solid ${hexToRgba(color, 0.45)}`,
          background: hexToRgba(color, 0.14),
          color: "#e2e8f0",
          display: "inline-flex",
          alignItems: "center",
          gap: "0.28rem",
          maxWidth: "220px",
        }}
        title={tooltipParts.join("\n")}
      >
        <span className="mts-dot-sm" style={{ backgroundColor: color }} />
        <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
          {mgName}
          {subText}
        </span>
      </span>
    );
  }
  if (rawGenre?.trim()) {
    return (
      <span className="ltr-badge genre" title={`Género: ${rawGenre}`}>
        {rawGenre}
      </span>
    );
  }
  return null;
}

const ChatTurnBubble = React.memo<ChatTurnBubbleProps>(
  ({ turn, isExpanded, onToggleExpanded, onOpenInspect, onRateTrack }) => {
    const isCollapsed = !isExpanded;
    const { activeItem, isPlaying, playItem, playQueue } = usePlayerState();
    const retrievalSteps = turn.retrievalSteps ?? [];
    const nonSynthesisCount = retrievalSteps.filter(
      (step) => !step.includes("Síntesis consolidada") && !step.includes("Síntesis final")
    ).length;
    const isMultiHopTrace = nonSynthesisCount > 1;
    return (
      <div className={`chat-bubble ${turn.role}`}>
        <div className="chat-bubble-meta">
          <span>{turn.role === "user" ? "Tú" : "Musicólogo IA"}</span>
          <div className="chat-meta-badges">
            {turn.usedBackend && (
              <span className="chat-engine-tag">
                {turn.usedModel ? `${turn.usedBackend} (${turn.usedModel})` : turn.usedBackend}
                {turn.isStreaming
                  ? " · generando…"
                  : turn.latencyMs !== undefined
                    ? ` · ${turn.latencyMs} ms`
                    : ""}
              </span>
            )}
          </div>
        </div>
        {(retrievalSteps.length > 0 || (turn.isStreaming && (turn.liveStatus || turn.liveReasoning))) && (
          <div className={`chat-hop-trace${isMultiHopTrace ? "" : " is-direct"}`}>
            <span className="chat-hop-trace-title">
              {isMultiHopTrace
                ? `Agente Multi-Herramienta (${retrievalSteps.length} pasos)`
                : retrievalSteps.length > 0
                  ? `Flujo Agéntico (${retrievalSteps.length} ${retrievalSteps.length === 1 ? "paso" : "pasos"})`
                  : "Agente en ejecución"}
            </span>
            {retrievalSteps.map((step, sIdx) => (
              <span key={sIdx} className="chat-hop-step">
                {formatRetrievalStep(step)}
              </span>
            ))}
            {turn.isStreaming && !turn.content && (turn.liveReasoning || turn.liveStatus) && (
              <div className="chat-hop-step chat-hop-live-status">
                <Loader2 size={11} className="spin chat-hop-live-spinner" />
                {turn.liveReasoning ? (
                  <>
                    <span className="chat-reasoning-prefix">
                      🧠 {turn.liveReasoningModel || turn.usedModel || "Agente"} razonando:
                    </span>
                    <span className="chat-reasoning-viewport">
                      <span className="chat-reasoning-stream">
                        {renderStreamableText(turn.liveReasoning, true)}
                      </span>
                    </span>
                  </>
                ) : (
                  <span key={turn.liveStatus} className="chat-status-fade">
                    {turn.liveStatus}
                  </span>
                )}
              </div>
            )}
          </div>
        )}
        {(Boolean(turn.content) ||
          (turn.isStreaming && retrievalSteps.length === 0 && !turn.liveStatus && !turn.liveReasoning)) && (
          <div className={`rag-msg-body${turn.isStreaming ? " is-streaming" : ""}`}>
            {turn.isStreaming && !turn.content ? (
              <div className="loading-inline">
                <Loader2 size={14} className="spin" /> Generando respuesta...
              </div>
            ) : (
              renderFormattedText(turn.content, Boolean(turn.isStreaming))
            )}
          </div>
        )}

        {turn.matchedTracks && turn.matchedTracks.length > 0 && (
          <div className="chat-matched-box">
            <div className="chat-matched-head">
              <div className="chat-matched-head-left">
                <span>
                  {turn.matchedTracks.length === 1
                    ? "1 canción recuperada"
                    : `${turn.matchedTracks.length} canciones recuperadas`}
                </span>
                <button
                  type="button"
                  className="btn-matched-toggle"
                  onClick={() => onToggleExpanded(turn.id, isCollapsed)}
                  aria-expanded={!isCollapsed}
                >
                  {isCollapsed ? (
                    <>
                      <ChevronDown size={13} /> Expandir
                    </>
                  ) : (
                    <>
                      <ChevronUp size={13} /> Contraer
                    </>
                  )}
                </button>
                <button
                  type="button"
                  className="btn-matched-toggle"
                  onClick={() =>
                    playQueue(
                      (turn.matchedTracks ?? []).map((t) => ({
                        queueKey: `local-${t.id}`,
                        scope: "local" as const,
                        trackId: t.id,
                        artworkTrackId: t.id,
                        title: t.title,
                        artist: t.artist,
                        album: t.album,
                      })),
                      0
                    )
                  }
                  title="Reproducir todas las canciones citadas en el reproductor global"
                >
                  <Play size={12} /> Reproducir ({turn.matchedTracks.length})
                </button>
              </div>
            </div>
            {!isCollapsed && (
              <div className="chat-matched-list">
                {turn.matchedTracks.map((mt) => {
                  const mtColor = resolveMacroThemeColor(mt.macro_theme_color, mt.macro_theme_id);
                  const mtVars = getMacroThemeCssVars(mtColor);
                  return (
                    <div
                      key={mt.id}
                      className={`chat-matched-item${mtColor ? " has-macro-theme" : ""}`}
                      style={mtVars}
                      {...createTrackCardTriggerProps(mt.title, () => onOpenInspect(mt))}
                    >
                      <div className="mts-bg-layer">
                        <BackdropArt trackId={mt.id} />
                        <div className="mts-bg-scrim ltr-bg-scrim" />
                      </div>
                      <TrackArtwork
                        trackId={mt.id}
                        size="sm"
                        pixelSize={38}
                        alt={`${mt.artist} — ${mt.title}`}
                      />
                      <div className="cmi-info">
                        <strong>
                          {mt.artist} — {mt.title}
                        </strong>
                        <span className="cmi-sub">
                          <span
                            className="mts-dot-sm"
                            style={{
                              backgroundColor: mtColor || "#64748b",
                              marginRight: "0.3rem",
                              verticalAlign: "middle",
                            }}
                          />
                          {mt.macro_theme_name || "Sin macro-tema"}
                          {mt.macro_genre?.trim()
                            ? ` · ${mt.macro_genre}${mt.clean_subgenres?.[0] ? ` (${mt.clean_subgenres[0]})` : ""}`
                            : mt.genre?.trim()
                              ? ` · ${mt.genre}`
                              : ""}
                          {mt.bpm ? ` · ${Math.round(mt.bpm)} BPM` : ""}
                          {mt.user_play_count ? ` · ${mt.user_play_count} escuchas` : ""}
                          {mt.key_quote ? ` · "${mt.key_quote}"` : ""}
                        </span>
                      </div>
                      <div className="cmi-actions">
                        <button
                          type="button"
                          className="btn-secondary-xs"
                          onClick={(e) => {
                            e.stopPropagation();
                            playItem(
                              {
                                queueKey: `local-${mt.id}`,
                                scope: "local",
                                trackId: mt.id,
                                artworkTrackId: mt.id,
                                title: mt.title,
                                artist: mt.artist,
                                album: mt.album,
                              },
                              (turn.matchedTracks ?? []).map((t) => ({
                                queueKey: `local-${t.id}`,
                                scope: "local" as const,
                                trackId: t.id,
                                artworkTrackId: t.id,
                                title: t.title,
                                artist: t.artist,
                                album: t.album,
                              }))
                            );
                          }}
                          title={
                            activeItem?.scope === "local" && activeItem.trackId === mt.id && isPlaying
                              ? "Pausar"
                              : "Reproducir en reproductor global"
                          }
                          aria-label={`Reproducir ${mt.title}`}
                        >
                          {activeItem?.scope === "local" && activeItem.trackId === mt.id && isPlaying ? (
                            <Pause size={12} />
                          ) : (
                            <Play size={12} />
                          )}
                        </button>
                        <PlexStarRating
                          trackId={mt.id}
                          rating={mt.user_rating ?? 0}
                          size="sm"
                          showValue={false}
                          onRated={(tid, newRating) => onRateTrack(tid, newRating)}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>
    );
  }
);
ChatTurnBubble.displayName = "ChatTurnBubble";

export const LyricsTab: React.FC<LyricsTabProps> = ({
  externalChatPrompt = null,
  onNavigateToSettings,
}) => {
  // Resumen de BD Temática
  const [overview, setOverview] = useState<LyricsDatabaseOverviewResponse | null>(null);
  const [globalTopics, setGlobalTopics] = useState<LyricsTopicClusterItem[]>([]);
  const [loadingOverview, setLoadingOverview] = useState<boolean>(false);
  const [initialBlocksLoaded, setInitialBlocksLoaded] = useState<boolean>(false);

  // Estados de procesos en segundo plano
  const [captureStatus, setCaptureStatus] = useState<LyricsCaptureStatusResponse | null>(null);
  const [llmStatus, setLlmStatus] = useState<LyricsLLMStatusResponse | null>(null);
  const [albumLlmStatus, setAlbumLlmStatus] = useState<AlbumLyricsLLMStatusResponse | null>(null);
  const [rebuildingClusters, setRebuildingClusters] = useState<boolean>(false);
  const [clearingTarget, setClearingTarget] = useState<"lyrics" | "tracks_llm" | "albums" | null>(null);
  const [pipelineCardDismissed, setPipelineCardDismissed] = useState<boolean>(false);

  // Configuración unificada del pipeline (Captura + LLM + Álbumes)
  const [useLrclib, setUseLrclib] = useState<boolean>(true);
  const [includeNotFound, setIncludeNotFound] = useState<boolean>(false);

  const [llmBackendChoice, setLlmBackendChoice] = useState<
    "auto" | "ollama"
  >("ollama");
  const [forceReanalyzeLlm, setForceReanalyzeLlm] = useState<boolean>(false);

  // Ajustes avanzados LM Studio / Ollama
  const [showSettings, setShowSettings] = useState<boolean>(false);
  const [settings, setSettings] = useState<LyricsSettingsResponse | null>(null);
  const [ollamaUrlInput, setOllamaUrlInput] = useState<string>("http://localhost:1234/v1");
  const [savedLlmEndpoints, setSavedLlmEndpoints] = useState<LlmEndpointPreset[]>(() =>
    loadSavedLlmEndpoints()
  );
  const llmHostContext = useMemo<LlmServerHostContext>(
    () => ({
      backendHostIp: settings?.backend_host_ip,
      backendHostname: settings?.backend_hostname,
      extraEndpoints: settings?.extra_llm_endpoints,
    }),
    [
      settings?.backend_host_ip,
      settings?.backend_hostname,
      settings?.extra_llm_endpoints,
    ]
  );
  useEffect(() => {
    setSavedLlmEndpoints(loadSavedLlmEndpoints(llmHostContext));
  }, [llmHostContext]);
  const [ollamaModelInput, setOllamaModelInput] = useState<string>("qwen/qwen3.5-9b");
  const [contextWindowInput, setContextWindowInput] = useState<number>(65536);
  const [llmApiKeyInput, setLlmApiKeyInput] = useState<string>("");
  const [geniusTokenInput, setGeniusTokenInput] = useState<string>("");
  const [savingSettings, setSavingSettings] = useState<boolean>(false);
  const [refreshingModels, setRefreshingModels] = useState<boolean>(false);
  const [feedbackBanner, setFeedbackBanner] = useState<string>("");

  // Explorador y búsqueda FTS5 / Álbumes
  const [explorerMode, setExplorerMode] = useState<"tracks" | "albums">("tracks");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [debouncedSearchQuery, setDebouncedSearchQuery] = useState<string>("");
  const [selectedMacroThemeId, setSelectedMacroThemeId] = useState<number | null>(null);
  const [selectedTopicId, setSelectedTopicId] = useState<number | null>(null);
  const [macroGenreFilterId, setMacroGenreFilterId] = useState<number | null>(null);
  const [statusFilter, setStatusFilter] = useState<string>("analyzed");
  const [languageFilter, setLanguageFilter] = useState<string>("");
  const [filtersOpen, setFiltersOpen] = useState<boolean>(false);
  const filtersPopoverRef = useRef<HTMLDivElement | null>(null);
  const [starsFilterEnabled, setStarsFilterEnabled] = useState<boolean>(false);
  const [starsUnratedOnly, setStarsUnratedOnly] = useState<boolean>(false);
  const [minStars, setMinStars] = useState<number>(1);
  const [maxStars, setMaxStars] = useState<number>(5);
  const [playsFilterEnabled, setPlaysFilterEnabled] = useState<boolean>(false);
  const [minPlaysInput, setMinPlaysInput] = useState<string>("");
  const [maxPlaysInput, setMaxPlaysInput] = useState<string>("");
  const [debouncedMinPlays, setDebouncedMinPlays] = useState<number | null>(null);
  const [debouncedMaxPlays, setDebouncedMaxPlays] = useState<number | null>(null);
  const [addedDateFilterEnabled, setAddedDateFilterEnabled] = useState<boolean>(false);
  const [minAddedDateInput, setMinAddedDateInput] = useState<string>("");
  const [maxAddedDateInput, setMaxAddedDateInput] = useState<string>("");
  const [trackSortBy, setTrackSortBy] = useState<LyricsTrackSortBy>("plays");
  const [trackSortDir, setTrackSortDir] = useState<SortDirection>("desc");
  const [albumSortBy, setAlbumSortBy] = useState<LyricsAlbumSortBy>("plays");
  const [albumSortDir, setAlbumSortDir] = useState<SortDirection>("desc");
  const [searchResults, setSearchResults] = useState<LyricsDatabaseTrackItem[]>([]);
  const [searchTotal, setSearchTotal] = useState<number>(0);
  const [loadingSearch, setLoadingSearch] = useState<boolean>(false);
  const [loadingMoreSearch, setLoadingMoreSearch] = useState<boolean>(false);
  const [hasMoreSearch, setHasMoreSearch] = useState<boolean>(false);
  const [albumResults, setAlbumResults] = useState<LyricAlbumProfileItem[]>([]);
  const [albumTotal, setAlbumTotal] = useState<number>(0);
  const [loadingAlbums, setLoadingAlbums] = useState<boolean>(false);
  const [loadingMoreAlbums, setLoadingMoreAlbums] = useState<boolean>(false);
  const [hasMoreAlbums, setHasMoreAlbums] = useState<boolean>(false);
  const [inspectAlbum, setInspectAlbum] = useState<LyricAlbumProfileItem | null>(null);
  const inspectAlbumIdRef = useRef<number | null>(null);
  useEffect(() => {
    inspectAlbumIdRef.current = inspectAlbum?.id ?? null;
  }, [inspectAlbum?.id]);

  // Modal de detalle de letra individual
  const [inspectTrack, setInspectTrack] = useState<InspectTrackSummary | null>(null);
  const [inspectDetail, setInspectDetail] = useState<TrackLyricsDetailResponse | null>(null);
  const [loadingInspect, setLoadingInspect] = useState<boolean>(false);
  const [inspectError, setInspectError] = useState<string>("");
  const [editingManualLyrics, setEditingManualLyrics] = useState<boolean>(false);

  // Chatbot Local RAG (persistido en ChatContext entre pestañas y en SQLite)
  const {
    sessions: chatSessions,
    activeSessionId,
    chatTurns,
    chatLoading,
    followupPrompts,
    followupLoading,
    sendChatMessage,
    stopChatStream,
    startNewSession,
    updateTrackRatingInTurns,
  } = useChatContext();
  const [sessionsDrawerOpen, setSessionsDrawerOpen] = useState<boolean>(false);
  const [chatInput, setChatInput] = useState<string>("");
  const [scopeChatToMacro, setScopeChatToMacro] = useState<boolean>(false);
  const hasActiveThemeScope = selectedMacroThemeId !== null || selectedTopicId !== null;
  const scopedTopicId = scopeChatToMacro && selectedTopicId !== null ? selectedTopicId : null;
  const scopedMacroThemeId = scopeChatToMacro && selectedTopicId === null ? selectedMacroThemeId : null;
  const [initialPrompts, setInitialPrompts] = useState<string[]>([]); // vacío hasta que el backend responda (evita mostrar y cambiar plantillas)
  const [loadingInitialPrompts, setLoadingInitialPrompts] = useState<boolean>(false);
  const [expandedMatchedByTurn, setExpandedMatchedByTurn] = useState<Record<string, boolean>>({});
  const chatScrollRef = useRef<HTMLDivElement | null>(null);
  const shouldAutoScrollRef = useRef<boolean>(true);
  const tracksListRef = useRef<HTMLDivElement | null>(null);
  const albumsListRef = useRef<HTMLDivElement | null>(null);
  const resultsBlockRef = useRef<HTMLDivElement | null>(null);
  const chatInputRef = useRef<HTMLTextAreaElement | null>(null);
  const handledExternalPromptNonceRef = useRef<number | null>(null);
  const followupReqIdRef = useRef<number>(0);

  useEffect(() => {
    if (!externalChatPrompt || !externalChatPrompt.prompt) return;
    if (handledExternalPromptNonceRef.current === externalChatPrompt.nonce) return;
    handledExternalPromptNonceRef.current = externalChatPrompt.nonce;
    setChatInput(externalChatPrompt.prompt);
    requestAnimationFrame(() => {
      chatInputRef.current?.focus();
      chatInputRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  }, [externalChatPrompt]);
  const seenFollowupsRef = useRef<string[]>([]);
  const searchReqIdRef = useRef<number>(0);
  const searchAbortRef = useRef<AbortController | null>(null);
  const searchMoreAbortRef = useRef<AbortController | null>(null);
  const loadingMoreSearchRef = useRef<boolean>(false);
  const searchOffsetRef = useRef<number>(0);
  const albumReqIdRef = useRef<number>(0);
  const albumAbortRef = useRef<AbortController | null>(null);
  const albumMoreAbortRef = useRef<AbortController | null>(null);
  const loadingMoreAlbumsRef = useRef<boolean>(false);
  const albumOffsetRef = useRef<number>(0);
  const isMountedRef = useRef<boolean>(true);

  const hasUserAsked = chatTurns.some((t) => t.id !== "welcome" && t.role === "user");

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      if (searchAbortRef.current) {
        searchAbortRef.current.abort();
        searchAbortRef.current = null;
      }
      if (searchMoreAbortRef.current) {
        searchMoreAbortRef.current.abort();
        searchMoreAbortRef.current = null;
      }
      if (albumAbortRef.current) {
        albumAbortRef.current.abort();
        albumAbortRef.current = null;
      }
      if (albumMoreAbortRef.current) {
        albumMoreAbortRef.current.abort();
        albumMoreAbortRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!hasActiveThemeScope) {
      setScopeChatToMacro(false);
    }
  }, [hasActiveThemeScope]);

  useEffect(() => {
    if (selectedMacroThemeId === null && overview?.topics) {
      setGlobalTopics(overview.topics);
    }
  }, [overview, selectedMacroThemeId]);

  const loadOverview = useCallback(async () => {
    try {
      setLoadingOverview(true);
      const ov = await apiClient.getLyricsDatabaseOverview(selectedMacroThemeId, 100);
      setOverview(ov);
    } catch (err) {
      console.error("Error cargando resumen lírico:", err);
    } finally {
      setLoadingOverview(false);
    }
  }, [selectedMacroThemeId]);

  const loadSettingsAndStatus = useCallback(async (refresh: boolean = false) => {
    try {
      setRefreshingModels(true);
      const [st, cap, llm, albLlm] = await Promise.all([
        apiClient.getLyricsSettings(refresh),
        apiClient.getLyricsCaptureStatus(),
        apiClient.getLyricsLLMStatus(),
        apiClient.getAlbumLyricsLLMStatus(),
      ]);
      setSettings(st);
      setLlmBackendChoice(st.llm_backend === "auto" ? "auto" : "ollama");
      setOllamaUrlInput(st.ollama_base_url || "http://localhost:1234/v1");
      setOllamaModelInput(
        resolveSelectedModel(st.ollama_model, st.ollama_available_models)
      );
      if (st.context_window) {
        setContextWindowInput(st.context_window);
      }
      setCaptureStatus(cap);
      setLlmStatus(llm);
      setAlbumLlmStatus(albLlm);
    } catch (err) {
      console.error("Error cargando ajustes/estado LLM:", err);
    } finally {
      setRefreshingModels(false);
    }
  }, []);

  const loadOverviewAndSettings = useCallback(
    async (refresh: boolean = false) => {
      await Promise.all([loadOverview(), loadSettingsAndStatus(refresh)]);
    },
    [loadOverview, loadSettingsAndStatus]
  );

  const suggestionsReqIdRef = useRef<number>(0);

  const loadInitialSuggestions = useCallback(async () => {
    // Solo se aplica la respuesta de la última petición (evita parpadeos por respuestas fuera de orden)
    const reqId = ++suggestionsReqIdRef.current;
    try {
      setLoadingInitialPrompts(true);
      const res = await apiClient.getLyricsChatSuggestions(
        6,
        scopedMacroThemeId,
        scopedTopicId
      );
      if (reqId !== suggestionsReqIdRef.current) return;
      if (Array.isArray(res.questions) && res.questions.length > 0) {
        setInitialPrompts(res.questions.slice(0, 6));
      } else {
        setInitialPrompts((prev) => (prev.length > 0 ? prev : FALLBACK_QUICK_PROMPTS));
      }
    } catch (err) {
      if (reqId !== suggestionsReqIdRef.current) return;
      console.error("Error cargando sugerencias dinámicas de chat:", err);
      // Solo si falla el backend se muestran las de respaldo
      setInitialPrompts((prev) => (prev.length > 0 ? prev : FALLBACK_QUICK_PROMPTS));
    } finally {
      if (reqId === suggestionsReqIdRef.current) {
        setLoadingInitialPrompts(false);
      }
    }
  }, [scopedMacroThemeId, scopedTopicId]);

  useEffect(() => {
    if (!searchQuery.trim()) {
      setDebouncedSearchQuery("");
      return;
    }
    const timer = setTimeout(() => {
      setDebouncedSearchQuery(searchQuery);
    }, 180);
    return () => clearTimeout(timer);
  }, [searchQuery]);

  useEffect(() => {
    if (!playsFilterEnabled) {
      setDebouncedMinPlays(null);
      setDebouncedMaxPlays(null);
      return;
    }
    const timer = setTimeout(() => {
      setDebouncedMinPlays(parseNonNegInt(minPlaysInput));
      setDebouncedMaxPlays(parseNonNegInt(maxPlaysInput));
    }, 180);
    return () => clearTimeout(timer);
  }, [playsFilterEnabled, minPlaysInput, maxPlaysInput]);

  useEffect(() => {
    if (!filtersOpen) return;
    const handleOutside = (e: MouseEvent) => {
      if (
        filtersPopoverRef.current &&
        !filtersPopoverRef.current.contains(e.target as Node)
      ) {
        setFiltersOpen(false);
      }
    };
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setFiltersOpen(false);
      }
    };
    document.addEventListener("mousedown", handleOutside);
    document.addEventListener("keydown", handleKey);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
      document.removeEventListener("keydown", handleKey);
    };
  }, [filtersOpen]);

  const effectiveMinRating: number | null = !starsFilterEnabled
    ? null
    : starsUnratedOnly
      ? null
      : minStars;
  const effectiveMaxRating: number | null = !starsFilterEnabled
    ? null
    : starsUnratedOnly
      ? 0.0
      : maxStars;
  const effectiveMinPlays: number | null = playsFilterEnabled ? debouncedMinPlays : null;
  const effectiveMaxPlays: number | null = playsFilterEnabled ? debouncedMaxPlays : null;

  const parsedMinAddedDate = normalizeYmdInput(minAddedDateInput);
  const parsedMaxAddedDate = normalizeYmdInput(maxAddedDateInput);
  const addedDateRangeInverted =
    addedDateFilterEnabled &&
    parsedMinAddedDate !== null &&
    parsedMaxAddedDate !== null &&
    parsedMinAddedDate > parsedMaxAddedDate;
  const effectiveMinAddedDate: string | null =
    addedDateFilterEnabled && !addedDateRangeInverted ? parsedMinAddedDate : null;
  const effectiveMaxAddedDate: string | null =
    addedDateFilterEnabled && !addedDateRangeInverted ? parsedMaxAddedDate : null;

  const activeFilterCount =
    (starsFilterEnabled ? 1 : 0) +
    (playsFilterEnabled && (effectiveMinPlays !== null || effectiveMaxPlays !== null) ? 1 : 0) +
    (addedDateFilterEnabled && (effectiveMinAddedDate !== null || effectiveMaxAddedDate !== null)
      ? 1
      : 0);
  const hasActiveMultiFilters = activeFilterCount > 0;

  const multiFilterSummaryParts: string[] = [];
  if (starsFilterEnabled) {
    if (starsUnratedOnly) {
      multiFilterSummaryParts.push("Sin valorar");
    } else if (minStars === maxStars) {
      multiFilterSummaryParts.push(`${minStars}★`);
    } else {
      multiFilterSummaryParts.push(`${minStars}–${maxStars}★`);
    }
  }
  if (playsFilterEnabled && (effectiveMinPlays !== null || effectiveMaxPlays !== null)) {
    if (effectiveMinPlays !== null && effectiveMaxPlays !== null) {
      multiFilterSummaryParts.push(
        effectiveMinPlays === effectiveMaxPlays
          ? `${effectiveMinPlays}▶`
          : `${effectiveMinPlays}–${effectiveMaxPlays}▶`
      );
    } else if (effectiveMinPlays !== null) {
      multiFilterSummaryParts.push(`≥${effectiveMinPlays}▶`);
    } else if (effectiveMaxPlays !== null) {
      multiFilterSummaryParts.push(`≤${effectiveMaxPlays}▶`);
    }
  }
  if (
    addedDateFilterEnabled &&
    (effectiveMinAddedDate !== null || effectiveMaxAddedDate !== null)
  ) {
    if (effectiveMinAddedDate !== null && effectiveMaxAddedDate !== null) {
      multiFilterSummaryParts.push(
        effectiveMinAddedDate === effectiveMaxAddedDate
          ? formatCompactYmd(effectiveMinAddedDate)
          : `${formatCompactYmd(effectiveMinAddedDate)}–${formatCompactYmd(effectiveMaxAddedDate)}`
      );
    } else if (effectiveMinAddedDate !== null) {
      multiFilterSummaryParts.push(`≥${formatCompactYmd(effectiveMinAddedDate)}`);
    } else if (effectiveMaxAddedDate !== null) {
      multiFilterSummaryParts.push(`≤${formatCompactYmd(effectiveMaxAddedDate)}`);
    }
  }
  const multiFilterSummaryLabel =
    multiFilterSummaryParts.length === 0
      ? "Filtros"
      : multiFilterSummaryParts.length === 1
        ? `Filtros: ${multiFilterSummaryParts[0]}`
        : `Filtros (${multiFilterSummaryParts.length}): ${multiFilterSummaryParts.join(" · ")}`;

  const parsedMinPlaysLive = parseNonNegInt(minPlaysInput);
  const parsedMaxPlaysLive = parseNonNegInt(maxPlaysInput);
  const playsRangeInverted =
    playsFilterEnabled &&
    parsedMinPlaysLive !== null &&
    parsedMaxPlaysLive !== null &&
    parsedMinPlaysLive > parsedMaxPlaysLive;

  const clearAllMultiFilters = useCallback(() => {
    setStarsFilterEnabled(false);
    setStarsUnratedOnly(false);
    setMinStars(1);
    setMaxStars(5);
    setPlaysFilterEnabled(false);
    setMinPlaysInput("");
    setMaxPlaysInput("");
    setAddedDateFilterEnabled(false);
    setMinAddedDateInput("");
    setMaxAddedDateInput("");
  }, []);

  const runSearch = useCallback(async () => {
    await fetchInitialExplorerBatch({
      reqIdRef: searchReqIdRef,
      abortRef: searchAbortRef,
      moreAbortRef: searchMoreAbortRef,
      loadingMoreRef: loadingMoreSearchRef,
      offsetRef: searchOffsetRef,
      listRef: tracksListRef,
      isMountedRef,
      setLoading: setLoadingSearch,
      setLoadingMore: setLoadingMoreSearch,
      setItems: setSearchResults,
      setTotal: setSearchTotal,
      setHasMore: setHasMoreSearch,
      fetchPage: (offset, signal) =>
        apiClient.searchLyricsDatabase(
          {
            q: debouncedSearchQuery,
            macro_theme_id: selectedMacroThemeId,
            topic_id: selectedTopicId,
            macro_genre_id: macroGenreFilterId,
            status: statusFilter || null,
            language: languageFilter || null,
            min_rating: effectiveMinRating,
            max_rating: effectiveMaxRating,
            min_plays: effectiveMinPlays,
            max_plays: effectiveMaxPlays,
            min_added_date: effectiveMinAddedDate,
            max_added_date: effectiveMaxAddedDate,
            sort_by: trackSortBy,
            sort_dir: trackSortDir,
            limit: EXPLORER_PAGE_SIZE,
            offset,
          },
          { signal }
        ),
      errorLabel: "Error buscando en BD de letras:",
    });
  }, [
    debouncedSearchQuery,
    selectedMacroThemeId,
    selectedTopicId,
    macroGenreFilterId,
    statusFilter,
    languageFilter,
    effectiveMinRating,
    effectiveMaxRating,
    effectiveMinPlays,
    effectiveMaxPlays,
    effectiveMinAddedDate,
    effectiveMaxAddedDate,
    trackSortBy,
    trackSortDir,
  ]);

  const loadMoreSearch = useCallback(async () => {
    await fetchNextExplorerBatch({
      loading: loadingSearch,
      hasMore: hasMoreSearch,
      reqIdRef: searchReqIdRef,
      moreAbortRef: searchMoreAbortRef,
      loadingMoreRef: loadingMoreSearchRef,
      offsetRef: searchOffsetRef,
      isMountedRef,
      setLoadingMore: setLoadingMoreSearch,
      setItems: setSearchResults,
      setTotal: setSearchTotal,
      setHasMore: setHasMoreSearch,
      fetchPage: (offset, signal) =>
        apiClient.searchLyricsDatabase(
          {
            q: debouncedSearchQuery,
            macro_theme_id: selectedMacroThemeId,
            topic_id: selectedTopicId,
            macro_genre_id: macroGenreFilterId,
            status: statusFilter || null,
            language: languageFilter || null,
            min_rating: effectiveMinRating,
            max_rating: effectiveMaxRating,
            min_plays: effectiveMinPlays,
            max_plays: effectiveMaxPlays,
            min_added_date: effectiveMinAddedDate,
            max_added_date: effectiveMaxAddedDate,
            sort_by: trackSortBy,
            sort_dir: trackSortDir,
            limit: EXPLORER_PAGE_SIZE,
            offset,
          },
          { signal }
        ),
      errorLabel: "Error cargando más pistas en BD de letras:",
    });
  }, [
    debouncedSearchQuery,
    selectedMacroThemeId,
    selectedTopicId,
    macroGenreFilterId,
    statusFilter,
    languageFilter,
    effectiveMinRating,
    effectiveMaxRating,
    effectiveMinPlays,
    effectiveMaxPlays,
    effectiveMinAddedDate,
    effectiveMaxAddedDate,
    trackSortBy,
    trackSortDir,
    hasMoreSearch,
    loadingSearch,
  ]);

  const loadAlbums = useCallback(async () => {
    await fetchInitialExplorerBatch({
      reqIdRef: albumReqIdRef,
      abortRef: albumAbortRef,
      moreAbortRef: albumMoreAbortRef,
      loadingMoreRef: loadingMoreAlbumsRef,
      offsetRef: albumOffsetRef,
      listRef: albumsListRef,
      isMountedRef,
      setLoading: setLoadingAlbums,
      setLoadingMore: setLoadingMoreAlbums,
      setItems: setAlbumResults,
      setTotal: setAlbumTotal,
      setHasMore: setHasMoreAlbums,
      fetchPage: (offset, signal) =>
        apiClient.getLyricAlbums(
          {
            q: debouncedSearchQuery,
            macro_theme_id: selectedMacroThemeId,
            macro_genre_id: macroGenreFilterId,
            min_rating: effectiveMinRating,
            max_rating: effectiveMaxRating,
            min_plays: effectiveMinPlays,
            max_plays: effectiveMaxPlays,
            min_added_date: effectiveMinAddedDate,
            max_added_date: effectiveMaxAddedDate,
            sort_by: albumSortBy,
            sort_dir: albumSortDir,
            limit: EXPLORER_PAGE_SIZE,
            offset,
          },
          { signal }
        ),
      errorLabel: "Error cargando álbumes analizados:",
    });
  }, [
    debouncedSearchQuery,
    selectedMacroThemeId,
    macroGenreFilterId,
    effectiveMinRating,
    effectiveMaxRating,
    effectiveMinPlays,
    effectiveMaxPlays,
    effectiveMinAddedDate,
    effectiveMaxAddedDate,
    albumSortBy,
    albumSortDir,
  ]);

  const loadMoreAlbums = useCallback(async () => {
    await fetchNextExplorerBatch({
      loading: loadingAlbums,
      hasMore: hasMoreAlbums,
      reqIdRef: albumReqIdRef,
      moreAbortRef: albumMoreAbortRef,
      loadingMoreRef: loadingMoreAlbumsRef,
      offsetRef: albumOffsetRef,
      isMountedRef,
      setLoadingMore: setLoadingMoreAlbums,
      setItems: setAlbumResults,
      setTotal: setAlbumTotal,
      setHasMore: setHasMoreAlbums,
      fetchPage: (offset, signal) =>
        apiClient.getLyricAlbums(
          {
            q: debouncedSearchQuery,
            macro_theme_id: selectedMacroThemeId,
            macro_genre_id: macroGenreFilterId,
            min_rating: effectiveMinRating,
            max_rating: effectiveMaxRating,
            min_plays: effectiveMinPlays,
            max_plays: effectiveMaxPlays,
            min_added_date: effectiveMinAddedDate,
            max_added_date: effectiveMaxAddedDate,
            sort_by: albumSortBy,
            sort_dir: albumSortDir,
            limit: EXPLORER_PAGE_SIZE,
            offset,
          },
          { signal }
        ),
      errorLabel: "Error cargando más álbumes analizados:",
    });
  }, [
    debouncedSearchQuery,
    selectedMacroThemeId,
    macroGenreFilterId,
    effectiveMinRating,
    effectiveMaxRating,
    effectiveMinPlays,
    effectiveMaxPlays,
    effectiveMinAddedDate,
    effectiveMaxAddedDate,
    albumSortBy,
    albumSortDir,
    hasMoreAlbums,
    loadingAlbums,
  ]);

  const handleTracksListScroll = useCallback(
    (e: React.UIEvent<HTMLDivElement>) => {
      if (isNearListBottom(e.currentTarget)) {
        void loadMoreSearch();
      }
    },
    [loadMoreSearch]
  );

  const handleAlbumsListScroll = useCallback(
    (e: React.UIEvent<HTMLDivElement>) => {
      if (isNearListBottom(e.currentTarget)) {
        void loadMoreAlbums();
      }
    },
    [loadMoreAlbums]
  );

  const handleSwitchExplorerMode = (nextMode: "tracks" | "albums") => {
    if (nextMode === explorerMode) return;
    if (nextMode === "albums") {
      if (ALBUM_SORT_OPTIONS.some((opt) => opt.value === trackSortBy)) {
        setAlbumSortBy(trackSortBy as LyricsAlbumSortBy);
        setAlbumSortDir(trackSortDir);
      }
    } else if (TRACK_SORT_OPTIONS.some((opt) => opt.value === albumSortBy)) {
      setTrackSortBy(albumSortBy as LyricsTrackSortBy);
      setTrackSortDir(albumSortDir);
    }
    setExplorerMode(nextMode);
  };

  const activeSortBy = explorerMode === "tracks" ? trackSortBy : albumSortBy;
  const activeSortDir = explorerMode === "tracks" ? trackSortDir : albumSortDir;
  const activeSortOptions = explorerMode === "tracks" ? TRACK_SORT_OPTIONS : ALBUM_SORT_OPTIONS;

  const handleSortByChange = (value: string) => {
    if (explorerMode === "tracks") {
      const opt = TRACK_SORT_OPTIONS.find((o) => o.value === value);
      if (!opt) return;
      setTrackSortBy(opt.value);
      setTrackSortDir(opt.defaultDir);
    } else {
      const opt = ALBUM_SORT_OPTIONS.find((o) => o.value === value);
      if (!opt) return;
      setAlbumSortBy(opt.value);
      setAlbumSortDir(opt.defaultDir);
    }
  };

  const handleToggleSortDir = () => {
    if (explorerMode === "tracks") {
      setTrackSortDir((prev) => (prev === "desc" ? "asc" : "desc"));
    } else {
      setAlbumSortDir((prev) => (prev === "desc" ? "asc" : "desc"));
    }
  };

  useEffect(() => {
    loadOverview();
  }, [loadOverview]);

  useEffect(() => {
    loadSettingsAndStatus(false);
  }, [loadSettingsAndStatus]);

  useEffect(() => {
    if (!initialBlocksLoaded && overview !== null && !loadingSearch) {
      setInitialBlocksLoaded(true);
    }
  }, [initialBlocksLoaded, overview, loadingSearch]);

  // Una sola generación al montar tras estabilizarse la carga inicial (y al cambiar el ámbito de macro-tema).
  // No depender directamente de overview/loadingSearch aquí: cambian en el polling y búsquedas posteriores.
  useEffect(() => {
    if (!hasUserAsked && initialBlocksLoaded) {
      loadInitialSuggestions();
    }
  }, [hasUserAsked, initialBlocksLoaded, loadInitialSuggestions]);

  useEffect(() => {
    runSearch();
  }, [runSearch]);

  useEffect(() => {
    loadAlbums();
  }, [loadAlbums]);

  // Polling secuencial seguro mientras captura, LLM por pista o LLM por álbum estén activos
  const anyLyricsJobRunning = Boolean(
    captureStatus?.is_running || llmStatus?.is_running || albumLlmStatus?.is_running
  );
  usePolling(
    async () => {
      try {
        const [cap, llm, albLlm, ov] = await Promise.all([
          apiClient.getLyricsCaptureStatus(),
          apiClient.getLyricsLLMStatus(),
          apiClient.getAlbumLyricsLLMStatus(),
          apiClient.getLyricsDatabaseOverview(selectedMacroThemeId, 100),
        ]);
        const wasTrackOrCapRunning = captureStatus?.is_running || llmStatus?.is_running;
        const wasAlbumRunning = albumLlmStatus?.is_running;
        setCaptureStatus(cap);
        setLlmStatus(llm);
        setAlbumLlmStatus(albLlm);
        setOverview(ov);
        if (wasTrackOrCapRunning && !cap.is_running && !llm.is_running) {
          runSearch();
          loadAlbums();
          const openAlbId = inspectAlbumIdRef.current;
          if (openAlbId != null) {
            apiClient
              .getLyricAlbumById(openAlbId)
              .then((freshAlbum) => {
                if (inspectAlbumIdRef.current === openAlbId) {
                  setInspectAlbum(freshAlbum);
                }
                setAlbumResults((prev) =>
                  prev.map((item) => (item.id === freshAlbum.id ? freshAlbum : item))
                );
              })
              .catch(() => {
                // ignorar error transitorio al refrescar modal abierto
              });
          }
        }
        if (wasAlbumRunning && !albLlm.is_running) {
          loadAlbums();
        }
      } catch {
        // ignorar errores transitorios de polling
      }
    },
    1500,
    anyLyricsJobRunning
  );

  const handleChatScroll = () => {
    const el = chatScrollRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    shouldAutoScrollRef.current = distanceFromBottom <= 48;
  };

  useEffect(() => {
    if (chatScrollRef.current && shouldAutoScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
    }
  }, [chatTurns, chatLoading]);

  const handleTrackRated = useCallback((trackId: number, newRating: number) => {
    setSearchResults((prev) =>
      prev.map((item) => (item.id === trackId ? { ...item, user_rating: newRating } : item))
    );
    updateTrackRatingInTurns(trackId, newRating);
    setAlbumResults((prev) =>
      prev.map((alb) => ({
        ...alb,
        tracks: alb.tracks.map((tr) =>
          tr.track_id === trackId ? { ...tr, user_rating: newRating } : tr
        ),
      }))
    );
    setInspectTrack((prev) =>
      prev && prev.id === trackId ? { ...prev, user_rating: newRating } : prev
    );
  }, []);

  const safeModelInput = (ollamaModelInput || "").trim();
  const selectedModelOverride = safeModelInput || undefined;
  const isLlmReady = Boolean(
    settings?.ollama_reachable && (settings?.ollama_available_models?.length ?? 0) > 0
  );

  const handleSwitchLlmEndpoint = async (targetUrl: string) => {
    const cleanUrl = normalizeLlmEndpointUrl(targetUrl);
    if (!cleanUrl) return;
    setOllamaUrlInput(cleanUrl);
    setLlmBackendChoice("ollama");
    try {
      setRefreshingModels(true);
      const updated = await apiClient.updateLyricsSettings({
        llm_backend: "ollama",
        ollama_base_url: cleanUrl,
      });
      setSettings(updated);
      setLlmBackendChoice(updated.llm_backend === "auto" ? "auto" : "ollama");
      setOllamaUrlInput(updated.ollama_base_url || cleanUrl);
      setOllamaModelInput(
        resolveSelectedModel(updated.ollama_model, updated.ollama_available_models, "")
      );
      const nextCtx: LlmServerHostContext = {
        backendHostIp: updated.backend_host_ip,
        backendHostname: updated.backend_hostname,
        extraEndpoints: updated.extra_llm_endpoints,
      };
      setFeedbackBanner(
        updated.ollama_reachable
          ? `Conectado a ${formatLlmEndpointBadge(updated.ollama_base_url, nextCtx)} (${updated.ollama_available_models.length} modelos).`
          : `Servidor cambiado a ${formatLlmEndpointBadge(updated.ollama_base_url, nextCtx)} (sin respuesta o sin modelos cargados).`
      );
    } catch (err) {
      setFeedbackBanner(
        err instanceof Error ? err.message : "Error cambiando de servidor LLM."
      );
    } finally {
      setRefreshingModels(false);
    }
  };

  const handleSaveCurrentEndpointPreset = () => {
    const clean = normalizeLlmEndpointUrl(ollamaUrlInput);
    if (!clean) return;
    setOllamaUrlInput(clean);
    setSavedLlmEndpoints(saveCustomLlmEndpoint(clean, undefined, llmHostContext));
  };

  const handleRemoveCustomEndpointPreset = (url: string) => {
    setSavedLlmEndpoints(removeCustomLlmEndpoint(url, llmHostContext));
  };

  const handleServerModelChange = async (newModel: string) => {
    setOllamaModelInput(newModel);
    try {
      const updated = await apiClient.updateLyricsSettings({ ollama_model: newModel });
      setSettings(updated);
    } catch (err) {
      setFeedbackBanner(
        err instanceof Error ? err.message : "Error actualizando el modelo de LM Studio / Ollama."
      );
    }
  };

  const handleStartUnifiedPipeline = async () => {
    try {
      setFeedbackBanner("");
      setPipelineCardDismissed(false);
      const capRes = await apiClient.startLyricsCapture({
        limit: 50000,
        use_lrclib: useLrclib,
        include_not_found: includeNotFound,
        include_instrumental: false,
        chain_llm: true,
        llm_backend: llmBackendChoice,
        llm_model_name: selectedModelOverride,
        llm_force: forceReanalyzeLlm,
        auto_cluster_topics: true,
        include_albums: true,
        album_limit: 10000,
      });
      setCaptureStatus(capRes);
      const [llmRes, albRes] = await Promise.all([
        apiClient.getLyricsLLMStatus(),
        apiClient.getAlbumLyricsLLMStatus(),
      ]);
      setLlmStatus(llmRes);
      setAlbumLlmStatus(albRes);
    } catch (err) {
      setFeedbackBanner(
        err instanceof Error ? err.message : "Error al iniciar el pipeline unificado."
      );
    }
  };

  const handleStartAlbumsOnlyLlm = async () => {
    const eligibleCount = summary?.albums_eligible ?? albumTotal;
    const pendingAlbums = Math.max(
      0,
      (summary?.albums_eligible ?? 0) - (summary?.albums_analyzed ?? 0)
    );
    const shouldForce = forceReanalyzeLlm || pendingAlbums === 0;
    if (
      shouldForce &&
      !forceReanalyzeLlm &&
      (summary?.albums_analyzed ?? 0) > 10 &&
      !window.confirm(
        `¿Re-analizar con IA los ${eligibleCount.toLocaleString("es-ES")} álbumes con el nuevo análisis narrativo extenso (sin reprocesar las canciones individuales)?`
      )
    ) {
      return;
    }
    try {
      setFeedbackBanner("");
      setPipelineCardDismissed(false);
      const albRes = await apiClient.startAlbumLyricsLLM({
        limit: 10000,
        backend: llmBackendChoice,
        model_name: selectedModelOverride,
        force: shouldForce,
      });
      setAlbumLlmStatus(albRes);
    } catch (err) {
      setFeedbackBanner(
        err instanceof Error ? err.message : "Error al iniciar el análisis IA de álbumes."
      );
    }
  };

  const handleRebuildTopics = async () => {
    try {
      setRebuildingClusters(true);
      const res = await apiClient.rebuildLyricsTopics();
      setFeedbackBanner(`Clustering completado: ${res.clustered_topics} sub-temas canónicos agrupados.`);
      await loadOverview();
      await runSearch();
    } catch (err) {
      setFeedbackBanner(err instanceof Error ? err.message : "Error al reagrupar sub-temas.");
    } finally {
      setRebuildingClusters(false);
    }
  };

  const handleClearLyricsTarget = async (target: "lyrics" | "tracks_llm" | "albums") => {
    const confirmMessages: Record<"lyrics" | "tracks_llm" | "albums", string> = {
      lyrics:
        "¿Seguro que deseas borrar todas las letras capturadas (.lrc y texto plano)?\n\nLos análisis temáticos de canciones y álbumes ya generados se conservarán.",
      tracks_llm:
        "¿Seguro que deseas borrar los análisis temáticos IA de canciones y los sub-temas agrupados?\n\nLas letras capturadas y los análisis de álbumes se conservarán.",
      albums:
        "¿Seguro que deseas borrar los análisis temáticos IA de álbumes?\n\nLas letras capturadas y los análisis de canciones se conservarán.",
    };
    const successMessages: Record<"lyrics" | "tracks_llm" | "albums", string> = {
      lyrics: "Letras capturadas borradas. Los análisis temáticos se han conservado.",
      tracks_llm: "Análisis temáticos de canciones y sub-temas borrados.",
      albums: "Análisis temáticos de álbumes borrados.",
    };
    if (!window.confirm(confirmMessages[target])) return;
    try {
      setClearingTarget(target);
      await apiClient.clearLyricsDatabase(target);
      setInspectTrack(null);
      if (target === "albums") {
        setInspectAlbum(null);
      }
      if (target === "tracks_llm") {
        setSelectedMacroThemeId(null);
        setSelectedTopicId(null);
      }
      setFeedbackBanner(successMessages[target]);
      await loadOverview();
      await runSearch();
      await loadAlbums();
    } catch (err) {
      setFeedbackBanner(
        err instanceof Error ? err.message : "Error al borrar los resultados seleccionados."
      );
    } finally {
      setClearingTarget(null);
    }
  };

  const handleSaveSettings = async () => {
    try {
      setSavingSettings(true);
      const payload: {
        llm_backend: "auto" | "ollama";
        ollama_base_url: string;
        ollama_model: string;
        context_window: number;
        llm_api_key?: string;
        genius_access_token?: string;
      } = {
        llm_backend: llmBackendChoice,
        ollama_base_url: ollamaUrlInput,
        ollama_model: ollamaModelInput,
        context_window: contextWindowInput,
      };
      if (llmApiKeyInput.trim()) {
        payload.llm_api_key = llmApiKeyInput.trim();
      }
      if (geniusTokenInput.trim()) {
        payload.genius_access_token = geniusTokenInput.trim();
      }
      const updated = await apiClient.updateLyricsSettings(payload);
      setSettings(updated);
      setOllamaUrlInput(updated.ollama_base_url || ollamaUrlInput);
      setOllamaModelInput(
        resolveSelectedModel(updated.ollama_model, updated.ollama_available_models, "")
      );
      if (updated.context_window) {
        setContextWindowInput(updated.context_window);
      }
      if (llmApiKeyInput.trim()) {
        setLlmApiKeyInput("");
      }
      if (geniusTokenInput.trim()) {
        setGeniusTokenInput("");
      }
      setFeedbackBanner("Configuración de LM Studio / Ollama y Genius guardada.");
    } catch (err) {
      setFeedbackBanner(err instanceof Error ? err.message : "Error guardando configuración.");
    } finally {
      setSavingSettings(false);
    }
  };

  const handleClearLlmApiKey = async () => {
    try {
      setSavingSettings(true);
      const updated = await apiClient.updateLyricsSettings({ llm_api_key: "" });
      setSettings(updated);
      setLlmApiKeyInput("");
      setFeedbackBanner("API Key de LM Studio eliminada.");
    } catch (err) {
      setFeedbackBanner(err instanceof Error ? err.message : "Error eliminando API Key de LM Studio.");
    } finally {
      setSavingSettings(false);
    }
  };

  const handleClearGeniusToken = async () => {
    try {
      setSavingSettings(true);
      const updated = await apiClient.updateLyricsSettings({ genius_access_token: "" });
      setSettings(updated);
      setGeniusTokenInput("");
      setFeedbackBanner("Token de Genius API eliminado.");
    } catch (err) {
      setFeedbackBanner(err instanceof Error ? err.message : "Error eliminando token de Genius.");
    } finally {
      setSavingSettings(false);
    }
  };

  const handleOpenInspect = useCallback(async (item: InspectTrackSummary) => {
    setInspectTrack(item);
    setInspectDetail(null);
    setInspectError("");
    setEditingManualLyrics(false);
    setLoadingInspect(true);
    try {
      const det = await apiClient.getTrackLyrics(item.id);
      setInspectDetail(det);
    } catch (err) {
      setInspectDetail(null);
      setInspectError(err instanceof Error ? err.message : "Error cargando detalle de letra.");
    } finally {
      setLoadingInspect(false);
    }
  }, []);

  const handleToggleTurnMatched = useCallback((turnId: string, nextExpanded: boolean) => {
    setExpandedMatchedByTurn((prev) => ({
      ...prev,
      [turnId]: nextExpanded,
    }));
  }, []);

  const handleResetChat = () => {
    shouldAutoScrollRef.current = true;
    startNewSession();
    setChatInput("");
    setExpandedMatchedByTurn({});
    void loadInitialSuggestions();
  };

  const handleSendChat = async (overridePrompt?: string) => {
    const q = (overridePrompt ?? chatInput).trim();
    if (!q || chatLoading || !isLlmReady) return;
    if (!overridePrompt) setChatInput("");
    shouldAutoScrollRef.current = true;
    const selectedModelOverride =
      llmBackendChoice === "ollama" ? ollamaModelInput.trim() || null : null;
    await sendChatMessage({
      query: q,
      backend: llmBackendChoice,
      modelName: selectedModelOverride,
      topK: 40,
      macroThemeId: scopedMacroThemeId,
      topicId: scopedTopicId,
    });
  };

  const summary = overview?.summary;
  const macroThemes = overview?.macro_themes || INITIAL_MACRO_THEME_FALLBACKS;
  const topics = overview?.topics || [];

  const capPct =
    captureStatus && captureStatus.total > 0
      ? Math.min(100, Math.round((captureStatus.processed / captureStatus.total) * 100))
      : 0;
  const llmPct =
    llmStatus && llmStatus.total > 0
      ? Math.min(100, Math.round((llmStatus.processed / llmStatus.total) * 100))
      : 0;
  const albumLlmPct =
    albumLlmStatus && albumLlmStatus.total > 0
      ? Math.min(100, Math.round((albumLlmStatus.processed / albumLlmStatus.total) * 100))
      : 0;

  useEffect(() => {
    if (
      captureStatus?.avg_query_seconds != null &&
      captureStatus.avg_query_seconds > 0 &&
      (captureStatus.queries_completed ?? 0) > 0
    ) {
      const k = `capture:${useLrclib ? "lrclib" : "local"}`;
      writeStoredQuerySpeed(k, captureStatus.avg_query_seconds);
    }
  }, [
    captureStatus?.avg_query_seconds,
    captureStatus?.queries_completed,
    useLrclib,
  ]);

  useEffect(() => {
    const persistedTrackAvg =
      llmStatus?.overall_avg_query_seconds ?? llmStatus?.avg_query_seconds;
    if (
      persistedTrackAvg != null &&
      persistedTrackAvg > 0 &&
      (llmStatus?.queries_completed ?? 0) > 0 &&
      llmStatus?.active_backend
    ) {
      const k = `${llmStatus.active_backend}:${llmStatus.active_model || ""}`;
      writeStoredQuerySpeed(k, persistedTrackAvg);
    }
  }, [
    llmStatus?.avg_query_seconds,
    llmStatus?.overall_avg_query_seconds,
    llmStatus?.queries_completed,
    llmStatus?.active_backend,
    llmStatus?.active_model,
  ]);

  useEffect(() => {
    const persistedAlbumAvg =
      albumLlmStatus?.overall_avg_query_seconds ?? albumLlmStatus?.avg_query_seconds;
    if (
      persistedAlbumAvg != null &&
      persistedAlbumAvg > 0 &&
      (albumLlmStatus?.queries_completed ?? 0) > 0 &&
      albumLlmStatus?.active_backend
    ) {
      const k = `album:${albumLlmStatus.active_backend}:${albumLlmStatus.active_model || ""}`;
      writeStoredQuerySpeed(k, persistedAlbumAvg);
    }
  }, [
    albumLlmStatus?.avg_query_seconds,
    albumLlmStatus?.overall_avg_query_seconds,
    albumLlmStatus?.queries_completed,
    albumLlmStatus?.active_backend,
    albumLlmStatus?.active_model,
  ]);

  const resolvedPreviewBackend = "ollama";
  const resolvedPreviewModel = ollamaModelInput || settings?.ollama_model || "";

  const captureSpeedKey = `capture:${useLrclib ? "lrclib" : "local"}`;
  const previewSpeedKey = `${resolvedPreviewBackend}:${resolvedPreviewModel}`;
  const albumSpeedKey = `album:${resolvedPreviewBackend}:${resolvedPreviewModel}`;

  const knownCaptureSec =
    captureStatus?.avg_query_seconds != null && captureStatus.avg_query_seconds > 0
      ? captureStatus.avg_query_seconds
      : readStoredQuerySpeed(captureSpeedKey) ?? (useLrclib ? 0.18 : 0.02);

  const trackStatusMatchesPreview =
    llmStatus?.active_backend === resolvedPreviewBackend &&
    (!resolvedPreviewModel || llmStatus?.active_model === resolvedPreviewModel);
  const trackStatusPreviewSpeed =
    llmStatus?.overall_avg_query_seconds ?? llmStatus?.avg_query_seconds;
  const knownTrackLlmSec =
    llmStatus?.is_running &&
    llmStatus.avg_query_seconds != null &&
    llmStatus.avg_query_seconds > 0
      ? llmStatus.avg_query_seconds
      : !llmStatus?.is_running &&
          trackStatusMatchesPreview &&
          trackStatusPreviewSpeed != null &&
          trackStatusPreviewSpeed > 0
        ? trackStatusPreviewSpeed
        : readStoredQuerySpeed(previewSpeedKey) ?? 2.5;

  const albumStatusMatchesPreview =
    albumLlmStatus?.active_backend === resolvedPreviewBackend &&
    (!resolvedPreviewModel || albumLlmStatus?.active_model === resolvedPreviewModel);
  const albumStatusPreviewSpeed =
    albumLlmStatus?.overall_avg_query_seconds ?? albumLlmStatus?.avg_query_seconds;
  const knownAlbumLlmSec =
    albumLlmStatus?.is_running &&
    albumLlmStatus.avg_query_seconds != null &&
    albumLlmStatus.avg_query_seconds > 0
      ? albumLlmStatus.avg_query_seconds
      : !albumLlmStatus?.is_running &&
          albumStatusMatchesPreview &&
          albumStatusPreviewSpeed != null &&
          albumStatusPreviewSpeed > 0
        ? albumStatusPreviewSpeed
        : readStoredQuerySpeed(albumSpeedKey) ?? 6.0;

  const rawCaptureCandidates =
    (summary?.lyrics_pending ?? 0) +
    (summary?.lyrics_error ?? 0) +
    (includeNotFound ? (summary?.lyrics_not_found ?? 0) : 0);
  const plannedCaptureCount = summary ? rawCaptureCandidates : 0;

  const rawTrackLlmCandidates = forceReanalyzeLlm
    ? (summary?.lyrics_found ?? 0) + plannedCaptureCount
    : (summary?.llm_pending ?? 0) + plannedCaptureCount;
  const plannedTrackCount = summary ? rawTrackLlmCandidates : 0;

  const plannedAlbumCount = summary
    ? forceReanalyzeLlm
      ? (summary.albums_eligible ?? 0)
      : Math.max(0, (summary.albums_eligible ?? 0) - (summary.albums_analyzed ?? 0))
    : 0;

  const anyPipelineRunning = Boolean(
    captureStatus?.is_running || llmStatus?.is_running || albumLlmStatus?.is_running
  );

  // Cálculo unificado del predictor (estimación previa al vuelo y tiempo restante en ejecución)
  const capRemainingItems = captureStatus?.is_running
    ? Math.max(0, (captureStatus.total ?? 0) - (captureStatus.processed ?? 0))
    : 0;
  const capRemainingSec = captureStatus?.is_running
    ? (captureStatus.eta_seconds != null && captureStatus.eta_seconds > 0
        ? captureStatus.eta_seconds
        : capRemainingItems * knownCaptureSec)
    : !anyPipelineRunning
      ? plannedCaptureCount * knownCaptureSec
      : 0;

  const trackRemainingItems = llmStatus?.is_running
    ? Math.max(0, (llmStatus.total ?? 0) - (llmStatus.processed ?? 0))
    : captureStatus?.is_running
      ? plannedTrackCount
      : 0;
  const trackRemainingSec = llmStatus?.is_running
    ? (llmStatus.eta_seconds != null && llmStatus.eta_seconds > 0
        ? llmStatus.eta_seconds
        : trackRemainingItems * knownTrackLlmSec)
    : captureStatus?.is_running || !anyPipelineRunning
      ? plannedTrackCount * knownTrackLlmSec
      : 0;

  const albumRemainingItems = albumLlmStatus?.is_running
    ? Math.max(0, (albumLlmStatus.total ?? 0) - (albumLlmStatus.processed ?? 0))
    : captureStatus?.is_running || llmStatus?.is_running
      ? plannedAlbumCount
      : 0;
  const albumRemainingSec = albumLlmStatus?.is_running
    ? (albumLlmStatus.eta_seconds != null && albumLlmStatus.eta_seconds > 0
        ? albumLlmStatus.eta_seconds
        : albumRemainingItems * knownAlbumLlmSec)
    : (captureStatus?.is_running || llmStatus?.is_running || !anyPipelineRunning)
      ? plannedAlbumCount * knownAlbumLlmSec
      : 0;

  const unifiedPredictorBreakdown: React.ReactNode[] = [];
  if (!anyPipelineRunning) {
    if (plannedCaptureCount > 0) {
      unifiedPredictorBreakdown.push(
        <React.Fragment key="cap-plan">
          1/3 Letras: {plannedCaptureCount.toLocaleString("es-ES")} ×{" "}
          {formatQuerySpeed(knownCaptureSec, "pista")} (
          <strong>~{formatDurationCompact(capRemainingSec)}</strong>)
        </React.Fragment>
      );
    }
    if (plannedTrackCount > 0) {
      unifiedPredictorBreakdown.push(
        <React.Fragment key="trk-plan">
          2/3 Pistas IA: {plannedTrackCount.toLocaleString("es-ES")} ×{" "}
          {formatQuerySpeed(knownTrackLlmSec, "consulta")} (
          <strong>~{formatDurationCompact(trackRemainingSec)}</strong>)
        </React.Fragment>
      );
    }
    if (plannedAlbumCount > 0) {
      unifiedPredictorBreakdown.push(
        <React.Fragment key="alb-plan">
          3/3 Álbumes IA: {plannedAlbumCount.toLocaleString("es-ES")} ×{" "}
          {formatQuerySpeed(knownAlbumLlmSec, "álbum")} (
          <strong>~{formatDurationCompact(albumRemainingSec)}</strong>)
        </React.Fragment>
      );
    }
  } else {
    if (captureStatus?.is_running && capRemainingItems > 0) {
      unifiedPredictorBreakdown.push(
        <React.Fragment key="cap-run">
          1/3 Letras: {capRemainingItems.toLocaleString("es-ES")} rest. (
          <strong>~{formatDurationCompact(capRemainingSec)}</strong>)
        </React.Fragment>
      );
    }
    if (
      (llmStatus?.is_running && trackRemainingItems > 0) ||
      (captureStatus?.is_running && trackRemainingItems > 0)
    ) {
      unifiedPredictorBreakdown.push(
        <React.Fragment key="trk-run">
          2/3 Pistas IA: {trackRemainingItems.toLocaleString("es-ES")} ×{" "}
          {formatQuerySpeed(knownTrackLlmSec, "consulta")} (
          <strong>~{formatDurationCompact(trackRemainingSec)}</strong>)
        </React.Fragment>
      );
    }
    if (albumRemainingItems > 0) {
      unifiedPredictorBreakdown.push(
        <React.Fragment key="alb-run">
          3/3 Álbumes IA: {albumRemainingItems.toLocaleString("es-ES")} ×{" "}
          {formatQuerySpeed(knownAlbumLlmSec, "álbum")} (
          <strong>~{formatDurationCompact(albumRemainingSec)}</strong>)
        </React.Fragment>
      );
    }
  }
  const totalUnifiedPredictorSec = capRemainingSec + trackRemainingSec + albumRemainingSec;
  const unifiedPhaseLabel = captureStatus?.is_running
    ? `1/3 letras: ${captureStatus.phase}`
    : llmStatus?.is_running
      ? `2/3 pistas IA: ${llmStatus.phase}`
      : albumLlmStatus?.is_running
        ? `3/3 álbumes IA: ${albumLlmStatus.phase}`
        : llmStatus?.phase || captureStatus?.phase || "idle";

  const modalMacroColor = inspectTrack
    ? resolveMacroThemeColor(
        inspectDetail?.macro_theme_color ?? inspectTrack.macro_theme_color,
        inspectDetail?.macro_theme_id ?? inspectTrack.macro_theme_id
      )
    : null;
  const modalMacroName = inspectTrack
    ? inspectDetail?.macro_theme_name || inspectTrack.macro_theme_name || null
    : null;
  const modalThemeVars = getMacroThemeCssVars(modalMacroColor);
  const modalAlbumColor = inspectDetail?.album_profile
    ? resolveMacroThemeColor(
        inspectDetail.album_profile.macro_theme_color,
        inspectDetail.album_profile.macro_theme_id
      ) || modalMacroColor
    : null;
  const hasModalThemeCard = Boolean(
    inspectDetail &&
      (inspectDetail.summary ||
        inspectDetail.sub_topics.length > 0 ||
        inspectDetail.emotional_tone ||
        inspectDetail.key_quote ||
        inspectDetail.lyric_valence != null ||
        inspectDetail.poetic_density != null)
  );

  // Variables dinámicas del tema cohesivo "Alma Musical" sincronizadas con el Macro-Tema activo
  const activeMacroTheme = useMemo(
    () =>
      selectedMacroThemeId != null
        ? macroThemes.find((m) => m.id === selectedMacroThemeId) ?? null
        : null,
    [macroThemes, selectedMacroThemeId]
  );

  const activeMacroColor = activeMacroTheme
    ? resolveMacroThemeColor(activeMacroTheme.color_hex, activeMacroTheme.id)
    : null;

  const heroArtworkTrackId = useMemo(() => {
    if (activeMacroTheme?.artwork_track_ids?.length) {
      return activeMacroTheme.artwork_track_ids[0];
    }
    const withArt = macroThemes.find((m) => (m.artwork_track_ids?.length ?? 0) > 0);
    if (withArt?.artwork_track_ids?.length) {
      return withArt.artwork_track_ids[0];
    }
    return searchResults[0]?.id ?? null;
  }, [activeMacroTheme, macroThemes, searchResults]);

  const ltsThemeStyle = useMemo<React.CSSProperties | undefined>(() => {
    if (!activeMacroColor) return undefined;
    return {
      "--lts-accent": activeMacroColor,
      "--lts-border": hexToRgba(activeMacroColor, 0.34),
      "--lts-border-strong": hexToRgba(activeMacroColor, 0.6),
      "--lts-glow-soft": hexToRgba(activeMacroColor, 0.13),
      "--lts-glow-med": hexToRgba(activeMacroColor, 0.24),
      "--lts-divider": hexToRgba(activeMacroColor, 0.24),
    } as React.CSSProperties;
  }, [activeMacroColor]);

  const chatThemeStyle = useMemo<React.CSSProperties | undefined>(() => {
    if (!activeMacroColor) return undefined;
    const chatColor = scopeChatToMacro ? activeMacroColor : desaturateHex(activeMacroColor, 0.5);
    return {
      "--lts-chat-accent": chatColor,
      "--lts-chat-border": hexToRgba(chatColor, scopeChatToMacro ? 0.42 : 0.28),
      "--lts-chat-border-strong": hexToRgba(chatColor, scopeChatToMacro ? 0.68 : 0.48),
      "--lts-chat-glow-soft": hexToRgba(chatColor, scopeChatToMacro ? 0.16 : 0.1),
      "--lts-chat-glow-med": hexToRgba(chatColor, scopeChatToMacro ? 0.28 : 0.16),
    } as React.CSSProperties;
  }, [activeMacroColor, scopeChatToMacro]);

  const clampPct = (val: number) => Math.max(0, Math.min(100, Math.round(val)));
  const totalCompleted = summary?.total_completed_tracks ?? 0;
  const totalLyricsFound = summary?.lyrics_found ?? 0;
  const totalLlmAnalyzed = summary?.llm_analyzed ?? 0;
  const totalEligibleTracks = Math.max(
    1,
    totalCompleted - (summary?.instrumental_tracks ?? 0)
  );
  const kpiCompletedPct = totalCompleted > 0 ? 100 : 0;
  const kpiLyricsPct = clampPct((totalLyricsFound / totalEligibleTracks) * 100);
  const kpiLlmPct =
    totalLyricsFound > 0 ? clampPct((totalLlmAnalyzed / totalLyricsFound) * 100) : 0;
  const totalMacroCount = macroThemes.length || CANONICAL_LYRIC_THEMES.length;
  const kpiThemesPct = clampPct(
    ((summary?.macro_themes_populated ?? 0) / Math.max(1, totalMacroCount)) * 100
  );

  return (
    <div
      className={`lyrics-tab-container lts-soul-theme${
        activeMacroColor ? " has-active-theme" : ""
      }`}
      style={ltsThemeStyle}
    >
      {/* Cabecera + KPIs */}
      <header className="lyrics-tab-header">
        <div className="mts-bg-layer">
          <BackdropArt trackId={heroArtworkTrackId} />
          <div className="mts-bg-scrim lts-hero-scrim" />
        </div>
        <div className="lts-accent-bar" />
        <div className="lts-hero-title-wrap">
          <div className="lts-hero-icon" aria-hidden="true">
            <BookOpen size={19} />
          </div>
          <div className="lts-hero-title-text">
            <div className="lts-hero-heading-row">
              <h2>
                Base de Datos Temática de Letras, LM Studio / Ollama & Chatbot RAG
              </h2>
              {activeMacroTheme && (
                <span className="lts-active-theme-pill">
                  <span
                    className="mts-dot-sm"
                    style={{
                      backgroundColor: activeMacroColor || "#818cf8",
                      boxShadow: `0 0 8px ${activeMacroColor || "#818cf8"}`,
                    }}
                  />
                  <span>{activeMacroTheme.name}</span>
                  <button
                    type="button"
                    className="lts-active-theme-clear"
                    onClick={() => {
                      setSelectedMacroThemeId(null);
                      setSelectedTopicId(null);
                    }}
                    title="Quitar filtro de Macro-Tema"
                    aria-label="Quitar filtro de Macro-Tema"
                  >
                    <X size={11} />
                  </button>
                </span>
              )}
            </div>
            <p className="lyrics-subtitle">
              Captura letras locales (.lrc / metadata) y de LRCLIB, extrae temas con modelos servidos en LM Studio / Ollama, agrúpalos por similitud y consúltalos en el asistente RAG.
            </p>
          </div>
        </div>
        <div className="lyrics-header-actions">
          <button
            type="button"
            className="btn-secondary"
            onClick={() =>
              onNavigateToSettings
                ? onNavigateToSettings("ai_llm")
                : setShowSettings((v) => !v)
            }
            title={
              onNavigateToSettings
                ? "Abrir ajustes de LM Studio / Ollama y Genius en la pestaña Opciones"
                : undefined
            }
          >
            <span
              className="mts-dot-sm"
              style={{
                backgroundColor: settings?.ollama_reachable ? "#34d399" : "#64748b",
                boxShadow: settings?.ollama_reachable ? "0 0 6px #34d399" : "none",
              }}
            />
            <Settings2 size={15} />
            <span>
              {onNavigateToSettings
                ? "Ajustes IA (Opciones)"
                : showSettings
                ? "Ocultar Ajustes"
                : "Ajustes LM Studio / Ollama"}
            </span>
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => loadOverviewAndSettings(true)}
            disabled={loadingOverview}
          >
            <RefreshCw size={15} className={loadingOverview ? "spin" : ""} />
            <span>Actualizar</span>
          </button>
        </div>
      </header>

      <div className="lyrics-roadmap-note">
        <Sparkles size={13} />
        <span>
          <strong>Roadmap (TASK-035):</strong> A futuro esta pestaña se integrará con el{" "}
          <em>Laboratorio Acústico (Audio-LLM)</em> para cruzar análisis de audio y semántica lírica en un flujo unificado.
        </span>
      </div>

      {feedbackBanner && (
        <div className="lyrics-feedback-banner">
          <span>{feedbackBanner}</span>
          <button type="button" onClick={() => setFeedbackBanner("")}>
            <X size={14} />
          </button>
        </div>
      )}

      {/* KPIs */}
      <section className="lyrics-kpi-grid">
        <div className="lyrics-kpi-card">
          <span className="kpi-label">
            <span className="mts-dot-sm" style={{ backgroundColor: "#94a3b8" }} />
            Pistas Completadas
          </span>
          <strong className="kpi-val">
            {(summary?.total_completed_tracks ?? 0).toLocaleString("es-ES")}
          </strong>
          <span className="kpi-sub">
            {summary?.instrumental_tracks ?? 0} instrumentales omitidas
          </span>
          <div className="lts-kpi-bar">
            <div
              className="lts-kpi-bar-fill"
              style={{ width: `${kpiCompletedPct}%`, backgroundColor: "#94a3b8" }}
            />
          </div>
        </div>
        <div className="lyrics-kpi-card accent-cyan">
          <span className="kpi-label">
            <span className="mts-dot-sm" style={{ backgroundColor: "#38bdf8" }} />
            Letras Capturadas
          </span>
          <strong className="kpi-val">
            {(summary?.lyrics_found ?? 0).toLocaleString("es-ES")}
          </strong>
          <span className="kpi-sub">
            {summary?.lyrics_synced ?? 0} sincronizadas (.LRC) · {summary?.lyrics_pending ?? 0} pendientes
          </span>
          <div className="lts-kpi-bar">
            <div
              className="lts-kpi-bar-fill"
              style={{ width: `${kpiLyricsPct}%`, backgroundColor: "#38bdf8" }}
            />
          </div>
        </div>
        <div className="lyrics-kpi-card accent-purple">
          <span className="kpi-label">
            <span className="mts-dot-sm" style={{ backgroundColor: "#a855f7" }} />
            Analizadas por LLM
          </span>
          <strong className="kpi-val">
            {(summary?.llm_analyzed ?? 0).toLocaleString("es-ES")}
          </strong>
          <span className="kpi-sub">{summary?.llm_pending ?? 0} letras pendientes de análisis</span>
          <div className="lts-kpi-bar">
            <div
              className="lts-kpi-bar-fill"
              style={{ width: `${kpiLlmPct}%`, backgroundColor: "#a855f7" }}
            />
          </div>
        </div>
        <div className="lyrics-kpi-card accent-emerald">
          <span className="kpi-label">
            <span className="mts-dot-sm" style={{ backgroundColor: "#10b981" }} />
            Jerarquía Temática
          </span>
          <strong className="kpi-val">
            {(summary?.total_topics ?? 0).toLocaleString("es-ES")} sub-temas
          </strong>
          <span className="kpi-sub">
            {summary?.macro_themes_populated ?? 0}/{macroThemes.length || CANONICAL_LYRIC_THEMES.length} Macro-Temas ·{" "}
            {summary?.albums_analyzed ?? 0}/{summary?.albums_eligible ?? 0} álbumes
          </span>
          <div className="lts-kpi-bar">
            <div
              className="lts-kpi-bar-fill"
              style={{ width: `${kpiThemesPct}%`, backgroundColor: "#10b981" }}
            />
          </div>
        </div>
      </section>

      {/* Panel Colapsable de Ajustes LM Studio / Ollama */}
      {showSettings && (
        <section className="lyrics-settings-drawer">
          <div className="settings-grid">
            <div className="setting-field">
              <label>Motor LLM Preferido</label>
              <select
                value={llmBackendChoice}
                onChange={(e) =>
                  setLlmBackendChoice(
                    e.target.value as "auto" | "ollama"
                  )
                }
              >
                <option value="ollama">LM Studio / Ollama (URL Explícita · Local o LAN)</option>
                <option value="auto">Automático (Fallback a localhost si falla)</option>
              </select>
            </div>
            <div className="setting-field">
              <label>
                URL LM Studio / Ollama{" "}
                <span className={`probe-dot ${settings?.ollama_reachable ? "ok" : "off"}`}>
                  {settings?.ollama_reachable
                    ? `● Conectado · ${formatLlmEndpointBadge(settings?.ollama_base_url, llmHostContext)} (${settings?.ollama_available_models?.length || 0} modelos)`
                    : `○ No detectado (${formatLlmEndpointBadge(settings?.ollama_base_url || ollamaUrlInput, llmHostContext)})`}
                </span>
              </label>
              <input
                type="text"
                value={ollamaUrlInput}
                onChange={(e) => setOllamaUrlInput(e.target.value)}
                placeholder="Ej: http://localhost:1234/v1 o http://192.168.1.100:1234/v1"
              />
              <div className="llm-endpoint-chips">
                {savedLlmEndpoints.map((ep) => {
                  const active = isSameLlmEndpoint(ep.url, ollamaUrlInput);
                  return (
                    <span
                      key={ep.url}
                      className={`llm-endpoint-chip ${active ? "active" : ""}`}
                    >
                      <button
                        type="button"
                        className="llm-endpoint-chip-btn"
                        onClick={() => handleSwitchLlmEndpoint(ep.url)}
                        disabled={refreshingModels || savingSettings}
                        title={`Cambiar a ${ep.url}`}
                      >
                        {ep.label}
                      </button>
                      {!ep.builtin && (
                        <button
                          type="button"
                          className="llm-endpoint-chip-del"
                          onClick={() => handleRemoveCustomEndpointPreset(ep.url)}
                          title={`Eliminar ${ep.label}`}
                          aria-label={`Eliminar ${ep.label}`}
                        >
                          <X size={10} />
                        </button>
                      )}
                    </span>
                  );
                })}
                {normalizeLlmEndpointUrl(ollamaUrlInput) &&
                  !savedLlmEndpoints.some((ep) =>
                    isSameLlmEndpoint(ep.url, ollamaUrlInput)
                  ) && (
                    <button
                      type="button"
                      className="llm-endpoint-chip-add"
                      onClick={handleSaveCurrentEndpointPreset}
                      title="Guardar esta URL en los accesos rápidos"
                    >
                      + Guardar actual
                    </button>
                  )}
              </div>
            </div>
            <div className="setting-field">
              <label>
                API Key LM Studio (Opcional){" "}
                <span className={`probe-dot ${settings?.has_llm_api_key ? "ok" : "off"}`}>
                  {settings?.has_llm_api_key
                    ? `● ${settings.llm_api_key_masked || "Configurada"}`
                    : "○ Sin autenticación"}
                </span>
              </label>
              <div style={{ display: "flex", gap: "0.35rem" }}>
                <input
                  type="password"
                  value={llmApiKeyInput}
                  onChange={(e) => setLlmApiKeyInput(e.target.value)}
                  placeholder={
                    settings?.has_llm_api_key
                      ? "•••••••• (pegar nueva para reemplazar)"
                      : "Opcional (ej. sk-lm-...)"
                  }
                  style={{ flex: 1, minWidth: 0 }}
                />
                {settings?.has_llm_api_key && (
                  <button
                    type="button"
                    className="btn-secondary-xs"
                    onClick={handleClearLlmApiKey}
                    disabled={savingSettings}
                    title="Eliminar API Key de LM Studio guardada"
                  >
                    Limpiar
                  </button>
                )}
              </div>
            </div>
            <div className="setting-field">
              <label>Modelo LM Studio / Ollama</label>
              {(settings?.ollama_available_models || []).length > 0 ? (
                <select
                  value={ollamaModelInput}
                  onChange={(e) => handleServerModelChange(e.target.value)}
                >
                  {renderModelSelectOptions(settings?.ollama_available_models, ollamaModelInput)}
                </select>
              ) : (
                <input
                  type="text"
                  value={ollamaModelInput}
                  onChange={(e) => setOllamaModelInput(e.target.value)}
                  placeholder="ID del modelo cargado en LM Studio / Ollama"
                />
              )}
            </div>
            <div className="setting-field">
              <label>Ventana de Contexto (tokens)</label>
              <select
                value={contextWindowInput}
                onChange={(e) => setContextWindowInput(Number(e.target.value))}
              >
                <option value={16384}>16.384 tokens</option>
                <option value={32768}>32.768 tokens</option>
                <option value={65536}>65.536 tokens (Recomendado álbumes)</option>
                <option value={131072}>131.072 tokens</option>
                <option value={262144}>262.144 tokens</option>
              </select>
            </div>
            <div className="setting-field">
              <label>
                Genius API Token (Opcional){" "}
                <span className={`probe-dot ${settings?.has_genius_token ? "ok" : "off"}`}>
                  {settings?.has_genius_token
                    ? `● ${settings.genius_token_masked || "Configurado"}`
                    : "○ Búsqueda web"}
                </span>
              </label>
              <div style={{ display: "flex", gap: "0.35rem" }}>
                <input
                  type="password"
                  value={geniusTokenInput}
                  onChange={(e) => setGeniusTokenInput(e.target.value)}
                  placeholder={
                    settings?.has_genius_token
                      ? "•••••••• (escribir nuevo para reemplazar)"
                      : "Client Access Token de genius.com/api-clients"
                  }
                  style={{ flex: 1, minWidth: 0 }}
                />
                {settings?.has_genius_token && (
                  <button
                    type="button"
                    className="btn-secondary-xs"
                    onClick={handleClearGeniusToken}
                    disabled={savingSettings}
                    title="Eliminar token de Genius guardado"
                  >
                    Limpiar
                  </button>
                )}
              </div>
            </div>
          </div>
          <div className="settings-footer-row">
            {settings?.ollama_available_models && settings.ollama_available_models.length > 0 ? (
              <span className="settings-hint">
                Modelos detectados en LM Studio / Ollama: {settings.ollama_available_models.join(", ")}
              </span>
            ) : (
              <span className="settings-hint">
                Inicia el servidor en LM Studio (puerto 1234, local o LAN) u Ollama (puerto 11434) y pulsa Actualizar.
              </span>
            )}
            <button
              type="button"
              className="btn-primary-sm"
              onClick={handleSaveSettings}
              disabled={savingSettings}
            >
              {savingSettings ? "Guardando..." : "Guardar Ajustes"}
            </button>
          </div>
        </section>
      )}

      {/* Pipeline Unificado: 1. Letras -> 2. Extracción Temática Canciones -> 3. Álbumes */}
      <section className="lyrics-pipeline-grid">
        <div className="pipeline-box">
          <div className="pipeline-box-head">
            <h4>
              <Brain size={16} /> Pipeline Unificado: Captura de Letras y Extracción Temática IA
            </h4>
            <span className={`phase-chip${anyPipelineRunning ? " is-running" : ""}`}>
              {unifiedPhaseLabel}
            </span>
          </div>
          <div className="pipeline-options-row">
            <label>
              Motor IA:
              <select
                value={llmBackendChoice}
                onChange={(e) =>
                  setLlmBackendChoice(
                    e.target.value as "auto" | "ollama"
                  )
                }
              >
                <option value="ollama">LM Studio / Ollama</option>
                <option value="auto">Auto (Servidor Local)</option>
              </select>
            </label>
            {settings?.ollama_available_models && settings.ollama_available_models.length > 0 ? (
              <label>
                Modelo (LM Studio / Ollama):
                <select
                  value={ollamaModelInput}
                  onChange={(e) => handleServerModelChange(e.target.value)}
                >
                  {renderModelSelectOptions(settings.ollama_available_models, ollamaModelInput)}
                </select>
              </label>
            ) : (
              <span className="probe-dot off" style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                ○ Sin modelos detectados en LM Studio / Ollama
                <button
                  type="button"
                  className="btn-secondary-xs"
                  onClick={() => loadSettingsAndStatus(true)}
                  disabled={refreshingModels}
                  title="Buscar modelos en LM Studio / Ollama"
                >
                  <RefreshCw size={12} className={refreshingModels ? "spin" : ""} />
                </button>
              </span>
            )}
            <label className="chk-inline">
              <input
                type="checkbox"
                checked={useLrclib}
                onChange={(e) => setUseLrclib(e.target.checked)}
              />
              LRCLIB (gratis/.LRC)
            </label>
            <label className="chk-inline">
              <input
                type="checkbox"
                checked={includeNotFound}
                onChange={(e) => setIncludeNotFound(e.target.checked)}
              />
              Reintentar letras fallidas
            </label>
            <label className="chk-inline">
              <input
                type="checkbox"
                checked={forceReanalyzeLlm}
                onChange={(e) => setForceReanalyzeLlm(e.target.checked)}
              />
              Re-analizar IA
            </label>
          </div>
          <div className="pipeline-btns-row">
            {!anyPipelineRunning ? (
              <>
                <button
                  type="button"
                  className="btn-primary-sm purple"
                  onClick={handleStartUnifiedPipeline}
                  disabled={!isLlmReady}
                  title={
                    isLlmReady
                      ? "Ejecuta en orden: 1) Captura de letras pendientes, 2) Extracción temática IA de canciones y clustering, 3) Análisis de álbumes"
                      : "Inicia LM Studio con un modelo cargado para ejecutar el pipeline de análisis IA"
                  }
                >
                  <Sparkles size={14} /> Procesar Letras y Temas IA
                </button>
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={handleStartAlbumsOnlyLlm}
                  disabled={!isLlmReady}
                  title={
                    isLlmReady
                      ? "Ejecuta únicamente el análisis IA holístico y narrativo de álbumes (sin reprocesar las canciones individuales)"
                      : "Inicia LM Studio con un modelo cargado para analizar álbumes"
                  }
                >
                  <Disc size={14} />{" "}
                  {!forceReanalyzeLlm &&
                  Math.max(0, (summary?.albums_eligible ?? 0) - (summary?.albums_analyzed ?? 0)) > 0
                    ? `Analizar Álbumes (${Math.max(
                        0,
                        (summary?.albums_eligible ?? 0) - (summary?.albums_analyzed ?? 0)
                      )})`
                    : "Re-analizar solo Álbumes"}
                </button>
              </>
            ) : captureStatus?.is_running ? (
              <>
                {captureStatus.is_paused ? (
                  <button
                    type="button"
                    className="btn-primary-sm"
                    onClick={() =>
                      apiClient
                        .resumeLyricsCapture()
                        .then(setCaptureStatus)
                        .catch((err) =>
                          setFeedbackBanner(
                            err instanceof Error ? err.message : "Error al reanudar captura."
                          )
                        )
                    }
                  >
                    <Play size={14} /> Reanudar Letras
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() =>
                      apiClient
                        .pauseLyricsCapture()
                        .then(setCaptureStatus)
                        .catch((err) =>
                          setFeedbackBanner(
                            err instanceof Error ? err.message : "Error al pausar captura."
                          )
                        )
                    }
                  >
                    <Pause size={14} /> Pausar Letras
                  </button>
                )}
                <button
                  type="button"
                  className="btn-danger-sm"
                  onClick={() =>
                    apiClient
                      .stopLyricsCapture()
                      .then(setCaptureStatus)
                      .catch((err) =>
                        setFeedbackBanner(
                          err instanceof Error ? err.message : "Error al detener captura."
                        )
                      )
                  }
                >
                  <Square size={13} /> Detener
                </button>
              </>
            ) : llmStatus?.is_running ? (
              <>
                {llmStatus.is_paused ? (
                  <button
                    type="button"
                    className="btn-primary-sm"
                    onClick={() =>
                      apiClient
                        .resumeLyricsLLM()
                        .then(setLlmStatus)
                        .catch((err) =>
                          setFeedbackBanner(
                            err instanceof Error ? err.message : "Error al reanudar análisis LLM."
                          )
                        )
                    }
                  >
                    <Play size={14} /> Reanudar Pistas IA
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() =>
                      apiClient
                        .pauseLyricsLLM()
                        .then(setLlmStatus)
                        .catch((err) =>
                          setFeedbackBanner(
                            err instanceof Error ? err.message : "Error al pausar análisis LLM."
                          )
                        )
                    }
                  >
                    <Pause size={14} /> Pausar Pistas IA
                  </button>
                )}
                <button
                  type="button"
                  className="btn-danger-sm"
                  onClick={() =>
                    apiClient
                      .stopLyricsLLM()
                      .then(setLlmStatus)
                      .catch((err) =>
                        setFeedbackBanner(
                          err instanceof Error ? err.message : "Error al detener análisis LLM."
                        )
                      )
                  }
                >
                  <Square size={13} /> Detener
                </button>
              </>
            ) : (
              <>
                {albumLlmStatus?.is_paused ? (
                  <button
                    type="button"
                    className="btn-primary-sm"
                    onClick={() =>
                      apiClient
                        .resumeAlbumLyricsLLM()
                        .then(setAlbumLlmStatus)
                        .catch((err) =>
                          setFeedbackBanner(
                            err instanceof Error ? err.message : "Error al reanudar álbumes."
                          )
                        )
                    }
                  >
                    <Play size={14} /> Reanudar Álbumes
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() =>
                      apiClient
                        .pauseAlbumLyricsLLM()
                        .then(setAlbumLlmStatus)
                        .catch((err) =>
                          setFeedbackBanner(
                            err instanceof Error ? err.message : "Error al pausar álbumes."
                          )
                        )
                    }
                  >
                    <Pause size={14} /> Pausar Álbumes
                  </button>
                )}
                <button
                  type="button"
                  className="btn-danger-sm"
                  onClick={() =>
                    apiClient
                      .stopAlbumLyricsLLM()
                      .then(setAlbumLlmStatus)
                      .catch((err) =>
                        setFeedbackBanner(
                          err instanceof Error ? err.message : "Error al detener álbumes."
                        )
                      )
                  }
                >
                  <Square size={13} /> Detener Álbumes
                </button>
              </>
            )}
            <button
              type="button"
              className="btn-secondary"
              onClick={handleRebuildTopics}
              disabled={rebuildingClusters}
              title="Unifica sub-temas sinónimos entre canciones (Map-Reduce)"
            >
              <RefreshCw size={13} className={rebuildingClusters ? "spin" : ""} /> Reagrupar Sub-temas
            </button>
          </div>
          {unifiedPredictorBreakdown.length > 0 && totalUnifiedPredictorSec > 0 && (
            <div className="llm-eta-preview">
              <Clock size={12} />
              <span>
                {anyPipelineRunning ? "Tiempo restante estimado:" : "Estimación al vuelo:"}{" "}
                <strong>~{formatDurationCompact(totalUnifiedPredictorSec)}</strong>
                {unifiedPredictorBreakdown.map((item, idx) => (
                  <React.Fragment key={idx}> · {item}</React.Fragment>
                ))}
              </span>
            </div>
          )}
          {(anyPipelineRunning ||
            (!pipelineCardDismissed &&
              ((captureStatus?.processed ?? 0) > 0 ||
                (llmStatus?.processed ?? 0) > 0 ||
                (albumLlmStatus?.processed ?? 0) > 0))) && (() => {
            const capProcessed = captureStatus?.processed ?? 0;
            const llmProcessed = llmStatus?.processed ?? 0;
            const albProcessed = albumLlmStatus?.processed ?? 0;

            const step1State = captureStatus?.is_running
              ? "active"
              : llmStatus?.is_running || albumLlmStatus?.is_running || capProcessed > 0 || llmProcessed > 0 || albProcessed > 0
                ? "done"
                : "pending";
            const step2State = llmStatus?.is_running
              ? "active"
              : albumLlmStatus?.is_running || (!anyPipelineRunning && llmProcessed > 0) || albProcessed > 0
                ? "done"
                : "pending";
            const step3State = albumLlmStatus?.is_running
              ? "active"
              : !anyPipelineRunning && albProcessed > 0
                ? "done"
                : "pending";

            const cleanCaptureMessage = (captureStatus?.message || "").replace(
              /\s*·\s*Iniciando extracción temática IA\.{0,3}$/i,
              ""
            );
            const finalSummaryMessage =
              (albProcessed > 0 && albumLlmStatus?.message) ||
              (llmProcessed > 0 && llmStatus?.message) ||
              cleanCaptureMessage;

            const completedParts: string[] = [];
            if (capProcessed > 0) {
              completedParts.push(
                `Letras: ${captureStatus?.found ?? 0} encontradas (.LRC: ${captureStatus?.synced ?? 0})`
              );
            }
            if (llmProcessed > 0) {
              completedParts.push(
                `Pistas IA: ${llmProcessed}/${llmStatus?.total ?? llmProcessed} (${llmPct}%)`
              );
            }
            if (albProcessed > 0) {
              completedParts.push(
                `Álbumes IA: ${albProcessed}/${albumLlmStatus?.total ?? albProcessed} (${albumLlmPct}%)`
              );
            }

            return (
              <div className={`pipeline-wizard-card ${!anyPipelineRunning ? "completed" : ""}`}>
                <div className="pipeline-wizard-steps">
                  <div className="wizard-steps-track">
                    <span className={`wizard-step ${step1State}`}>
                      {step1State === "done" && <Check size={12} />}
                      Letras
                    </span>
                    <span className="wizard-step-sep">→</span>
                    <span className={`wizard-step ${step2State}`}>
                      {step2State === "done" && <Check size={12} />}
                      Pistas IA
                    </span>
                    <span className="wizard-step-sep">→</span>
                    <span className={`wizard-step ${step3State}`}>
                      {step3State === "done" && <Check size={12} />}
                      Álbumes IA
                    </span>
                  </div>
                  {!anyPipelineRunning && (
                    <button
                      type="button"
                      className="wizard-dismiss-btn"
                      onClick={() => setPipelineCardDismissed(true)}
                      title="Ocultar resumen del pipeline"
                    >
                      <X size={13} /> Ocultar
                    </button>
                  )}
                </div>

                {captureStatus?.is_running ? (
                  <div className="pipeline-progress-wrap">
                    <div className="progress-bar-track">
                      <div className="progress-bar-fill cyan" style={{ width: `${capPct}%` }} />
                    </div>
                    <div className="progress-meta">
                      <span>
                        Letras: {captureStatus.processed}/{captureStatus.total} ({capPct}%) · Encontradas:{" "}
                        <strong>{captureStatus.found}</strong> (.LRC: {captureStatus.synced})
                        {renderPhaseTimingMeta({
                          isRunning: captureStatus.is_running,
                          phase: captureStatus.phase,
                          processed: captureStatus.processed,
                          total: captureStatus.total,
                          avgQuerySeconds: captureStatus.avg_query_seconds,
                          fallbackAvgSeconds: knownCaptureSec,
                          etaSeconds: captureStatus.eta_seconds,
                          elapsedSeconds: captureStatus.elapsed_seconds,
                          queriesCompleted: captureStatus.queries_completed,
                          unitLabel: "pista",
                        })}
                      </span>
                      {captureStatus.current_track && (
                        <span className="current-track-lbl" title={captureStatus.current_track}>
                          {captureStatus.current_track}
                        </span>
                      )}
                    </div>
                    {captureStatus.message && (
                      <div className="progress-note">{captureStatus.message}</div>
                    )}
                  </div>
                ) : llmStatus?.is_running ? (
                  <div className="pipeline-progress-wrap">
                    <div className="progress-bar-track">
                      <div className="progress-bar-fill purple" style={{ width: `${llmPct}%` }} />
                    </div>
                    <div className="progress-meta">
                      <span>
                        Pistas IA: {llmStatus.processed}/{llmStatus.total} ({llmPct}%) · Motor:{" "}
                        <strong>{llmStatus.active_backend || llmBackendChoice}</strong>
                        {renderPhaseTimingMeta({
                          isRunning: llmStatus.is_running,
                          phase: llmStatus.phase,
                          processed: llmStatus.processed,
                          total: llmStatus.total,
                          avgQuerySeconds: llmStatus.avg_query_seconds,
                          fallbackAvgSeconds: knownTrackLlmSec,
                          etaSeconds: llmStatus.eta_seconds,
                          elapsedSeconds: llmStatus.elapsed_seconds,
                          queriesCompleted: llmStatus.queries_completed,
                          unitLabel: "consulta",
                        })}
                      </span>
                      {llmStatus.current_track && (
                        <span className="current-track-lbl" title={llmStatus.current_track}>
                          {llmStatus.current_track}
                        </span>
                      )}
                    </div>
                    {llmStatus.message && <div className="progress-note">{llmStatus.message}</div>}
                  </div>
                ) : albumLlmStatus?.is_running ? (
                  <div className="pipeline-progress-wrap">
                    <div className="progress-bar-track">
                      <div className="progress-bar-fill cyan" style={{ width: `${albumLlmPct}%` }} />
                    </div>
                    <div className="progress-meta">
                      <span>
                        Álbumes: {albumLlmStatus.processed}/{albumLlmStatus.total} ({albumLlmPct}%) · Motor:{" "}
                        <strong>{albumLlmStatus.active_backend || llmBackendChoice}</strong>
                        {renderPhaseTimingMeta({
                          isRunning: albumLlmStatus.is_running,
                          phase: albumLlmStatus.phase,
                          processed: albumLlmStatus.processed,
                          total: albumLlmStatus.total,
                          avgQuerySeconds: albumLlmStatus.avg_query_seconds,
                          fallbackAvgSeconds: knownAlbumLlmSec,
                          etaSeconds: albumLlmStatus.eta_seconds,
                          elapsedSeconds: albumLlmStatus.elapsed_seconds,
                          queriesCompleted: albumLlmStatus.queries_completed,
                          unitLabel: "álbum",
                        })}
                      </span>
                      {albumLlmStatus.current_album && (
                        <span className="current-track-lbl" title={albumLlmStatus.current_album}>
                          {albumLlmStatus.current_album}
                        </span>
                      )}
                    </div>
                    {albumLlmStatus.message && (
                      <div className="progress-note">{albumLlmStatus.message}</div>
                    )}
                  </div>
                ) : (
                  <div className="pipeline-progress-wrap">
                    <div className="progress-bar-track">
                      <div
                        className="progress-bar-fill emerald"
                        style={{ width: "100%" }}
                      />
                    </div>
                    <div className="progress-meta">
                      <span>{completedParts.join(" · ")}</span>
                    </div>
                    {finalSummaryMessage && (
                      <div className="progress-note">{finalSummaryMessage}</div>
                    )}
                  </div>
                )}
              </div>
            );
          })()}
        </div>
        <div className="pipeline-box pipeline-cleanup-box">
          <div className="pipeline-box-head">
            <h4>
              <Trash2 size={14} /> Limpieza
            </h4>
          </div>
          <div className="pipeline-cleanup-btns">
            <button
              type="button"
              className="btn-danger-sm"
              onClick={() => handleClearLyricsTarget("lyrics")}
              disabled={clearingTarget !== null}
              title="Borra únicamente las letras capturadas (.lrc y texto plano); conserva análisis temáticos"
            >
              <Trash2 size={13} /> {clearingTarget === "lyrics" ? "Borrando..." : "Borrar Letras"}
            </button>
            <button
              type="button"
              className="btn-danger-sm"
              onClick={() => handleClearLyricsTarget("tracks_llm")}
              disabled={clearingTarget !== null}
              title="Borra únicamente los análisis temáticos IA de canciones y sub-temas; conserva letras y álbumes"
            >
              <Trash2 size={13} />{" "}
              {clearingTarget === "tracks_llm" ? "Borrando..." : "Borrar Temas Canciones"}
            </button>
            <button
              type="button"
              className="btn-danger-sm"
              onClick={() => handleClearLyricsTarget("albums")}
              disabled={clearingTarget !== null}
              title="Borra únicamente los análisis temáticos IA de álbumes; conserva letras y canciones"
            >
              <Trash2 size={13} />{" "}
              {clearingTarget === "albums" ? "Borrando..." : "Borrar Temas Álbumes"}
            </button>
          </div>
        </div>
      </section>

      {/* Workspace Dividido: Izquierda BD Temática / Derecha Chatbot RAG */}
      <div className="lyrics-main-split">
        {/* Columna Izquierda: Explorador Temático & FTS5 */}
        <section className="lyrics-explorer-col">
          {/* Macro-Temas Canónicos (Tarjetas con Alma Musical) */}
          <MacroThemesShowcase
            macroThemes={macroThemes}
            allTopics={globalTopics.length > 0 ? globalTopics : topics}
            selectedMacroThemeId={selectedMacroThemeId}
            selectedTopicId={selectedTopicId}
            onSelectMacroTheme={(nextMacroId) => {
              setSelectedMacroThemeId(nextMacroId);
              setSelectedTopicId(null);
            }}
            onSelectSubTopic={(macroId, topicId) => {
              if (selectedTopicId === topicId) {
                setSelectedTopicId(null);
                return;
              }
              setSelectedMacroThemeId(macroId);
              setSelectedTopicId(topicId);
              if (explorerMode !== "tracks") {
                handleSwitchExplorerMode("tracks");
              }
            }}
            onScrollToResults={() => {
              resultsBlockRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
            }}
          />

          {/* Nube de Sub-Temas Agrupados */}
          <div className="explorer-block">
            <div className="block-title-row">
              <h3>
                <Tag size={16} /> Sub-Temas Agrupados ({topics.length})
              </h3>
              {selectedTopicId !== null && (
                <button
                  type="button"
                  className="btn-link-clear"
                  onClick={() => setSelectedTopicId(null)}
                >
                  Limpiar sub-tema
                </button>
              )}
            </div>
            {topics.length === 0 ? (
              <p className="empty-hint">
                Ejecuta «Procesar Letras y Temas IA» para poblar los sub-temas unificados de tu colección.
              </p>
            ) : (
              <div className="topics-cloud">
                {topics.slice(0, 48).map((tp) => {
                  const isSel = selectedTopicId === tp.id;
                  const tpColor = resolveMacroThemeColor(tp.macro_theme_color, tp.macro_theme_id);
                  return (
                    <button
                      key={tp.id}
                      type="button"
                      className={`topic-cloud-pill ${isSel ? "active" : ""}`}
                      style={
                        tpColor
                          ? {
                              borderColor: hexToRgba(tpColor, isSel ? 0.92 : 0.32),
                              backgroundColor: hexToRgba(tpColor, isSel ? 0.26 : 0.09),
                            }
                          : undefined
                      }
                      onClick={() => setSelectedTopicId((prev) => (prev === tp.id ? null : tp.id))}
                      title={`${tp.description} — Variantes: ${tp.keywords.join(", ")}`}
                    >
                      <span
                        className="topic-dot"
                        style={{ backgroundColor: tpColor || "#64748b" }}
                      />
                      <span>{tp.name}</span>
                      <span className="topic-cnt">{tp.track_count}</span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Buscador FTS5 / Explorador de Álbumes */}
          <div ref={resultsBlockRef} className="explorer-block">
            <div className="block-title-row">
              <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
                <h3>
                  <Filter size={16} />{" "}
                  {explorerMode === "tracks"
                    ? `Buscador Full-Text FTS5 (${searchTotal})`
                    : `Álbumes Analizados (${albumTotal})`}
                </h3>
                <div className="explorer-mode-tabs">
                  <button
                    type="button"
                    className={`explorer-mode-btn ${explorerMode === "tracks" ? "active" : ""}`}
                    onClick={() => handleSwitchExplorerMode("tracks")}
                  >
                    <FileText size={13} /> Pistas ({searchTotal})
                  </button>
                  <button
                    type="button"
                    className={`explorer-mode-btn ${explorerMode === "albums" ? "active" : ""}`}
                    onClick={() => handleSwitchExplorerMode("albums")}
                  >
                    <Disc size={13} /> Álbumes ({albumTotal})
                  </button>
                </div>
              </div>
            </div>

            <div className="lyrics-search-controls">
              <div className="search-input-box">
                <Search size={15} />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder={
                    explorerMode === "tracks"
                      ? "Buscar versos, sub-temas, resumen o artista (FTS5)..."
                      : "Buscar álbum, artista, concepto o motivo..."
                  }
                />
                {searchQuery && (
                  <button type="button" onClick={() => setSearchQuery("")}>
                    <X size={13} />
                  </button>
                )}
              </div>
              <select
                value={macroGenreFilterId ?? ""}
                onChange={(e) => {
                  const val = e.target.value;
                  setMacroGenreFilterId(val ? Number(val) : null);
                }}
                title="Filtrar por macro-género musical saneado"
                aria-label="Filtrar por macro-género musical"
              >
                <option value="">Todos los macro-géneros</option>
                {CANONICAL_MACRO_GENRES.map((mg) => (
                  <option key={mg.id} value={mg.id}>
                    {mg.name}
                  </option>
                ))}
              </select>
              {explorerMode === "tracks" && (
                <>
                  <select
                    value={statusFilter}
                    onChange={(e) => setStatusFilter(e.target.value)}
                    title="Filtrar por estado"
                  >
                    <option value="">Todos los estados</option>
                    <option value="analyzed">Analizados por IA</option>
                    <option value="found">Con letra disponible</option>
                    <option value="synced">Solo .LRC sincronizadas</option>
                    <option value="pending">Pendientes de letra</option>
                    <option value="not_found">No encontradas</option>
                    <option value="instrumental">Instrumentales</option>
                  </select>
                  <select
                    value={languageFilter}
                    onChange={(e) => setLanguageFilter(e.target.value)}
                    title="Filtrar por idioma"
                  >
                    <option value="">Todos los idiomas</option>
                    {Object.keys(summary?.language_counts || {}).map((lang) => (
                      <option key={lang} value={lang}>
                        {lang.toUpperCase()} ({summary?.language_counts[lang]})
                      </option>
                    ))}
                  </select>
                </>
              )}
              <div className="lyrics-multifilter-wrap" ref={filtersPopoverRef}>
                    <div
                      className={`lyrics-multifilter-pill${hasActiveMultiFilters ? " active" : ""}${
                        filtersOpen ? " open" : ""
                      }`}
                    >
                      <button
                        type="button"
                        className="lyrics-multifilter-pill-trigger"
                        onClick={() => setFiltersOpen((prev) => !prev)}
                        aria-expanded={filtersOpen}
                        aria-haspopup="dialog"
                        title="Filtrar por estrellas de Plex, reproducciones de Last.fm y fecha de añadido"
                      >
                        <Filter size={13} />
                        <span>{multiFilterSummaryLabel}</span>
                        <ChevronDown
                          size={13}
                          className={`lyrics-multifilter-chevron${filtersOpen ? " rotated" : ""}`}
                        />
                      </button>
                      {hasActiveMultiFilters && (
                        <button
                          type="button"
                          className="lyrics-multifilter-clear-x"
                          onClick={(e) => {
                            e.stopPropagation();
                            clearAllMultiFilters();
                          }}
                          title="Limpiar filtros activos"
                          aria-label="Limpiar filtros activos"
                        >
                          <X size={12} />
                        </button>
                      )}
                    </div>

                    {filtersOpen && (
                      <div
                        className="lyrics-multifilter-popover"
                        role="dialog"
                        aria-label="Filtros combinables"
                      >
                        <div className="lyrics-multifilter-header">
                          <span className="lyrics-multifilter-title">Filtros combinables</span>
                          {(starsFilterEnabled || playsFilterEnabled || addedDateFilterEnabled) && (
                            <button
                              type="button"
                              className="lyrics-multifilter-reset"
                              onClick={clearAllMultiFilters}
                            >
                              Limpiar
                            </button>
                          )}
                        </div>

                        <div className="lyrics-multifilter-chips">
                          <button
                            type="button"
                            className={`lyrics-multifilter-chip${starsFilterEnabled ? " active" : ""}`}
                            onClick={() => setStarsFilterEnabled((prev) => !prev)}
                          >
                            <Star size={12} />
                            <span>Estrellas</span>
                            {starsFilterEnabled && <Check size={11} />}
                          </button>
                          <button
                            type="button"
                            className={`lyrics-multifilter-chip${playsFilterEnabled ? " active" : ""}`}
                            onClick={() => setPlaysFilterEnabled((prev) => !prev)}
                          >
                            <Play size={12} />
                            <span>Reproducciones</span>
                            {playsFilterEnabled && <Check size={11} />}
                          </button>
                          <button
                            type="button"
                            className={`lyrics-multifilter-chip${addedDateFilterEnabled ? " active" : ""}`}
                            onClick={() => setAddedDateFilterEnabled((prev) => !prev)}
                          >
                            <Calendar size={12} />
                            <span>Fecha añadido</span>
                            {addedDateFilterEnabled && <Check size={11} />}
                          </button>
                        </div>

                        {!starsFilterEnabled && !playsFilterEnabled && !addedDateFilterEnabled && (
                          <p className="lyrics-multifilter-hint">
                            Selecciona uno o varios filtros para configurar sus límites.
                          </p>
                        )}

                        {starsFilterEnabled && (
                          <div className="lyrics-multifilter-section">
                            <div className="lyrics-multifilter-sec-head">
                              <span>
                                {explorerMode === "albums"
                                  ? "Media de estrellas (Plex)"
                                  : "Estrellas (Plex)"}
                              </span>
                              <button
                                type="button"
                                className={`lyrics-multifilter-unrated-btn${
                                  starsUnratedOnly ? " active" : ""
                                }`}
                                onClick={() => setStarsUnratedOnly((prev) => !prev)}
                              >
                                Sin valorar (0★)
                              </button>
                            </div>
                            {!starsUnratedOnly && (
                              <div className="lyrics-star-range-grid">
                                <div className="lyrics-star-range-row">
                                  <span className="lyrics-star-range-lbl">Mín</span>
                                  <div className="lyrics-star-steps">
                                    {[1, 2, 3, 4, 5].map((v) => {
                                      const isExact = minStars === v;
                                      const inRange = v >= minStars && v <= maxStars;
                                      return (
                                        <button
                                          key={`min-${v}`}
                                          type="button"
                                          className={`lyrics-star-step-btn${
                                            inRange ? " in-range" : ""
                                          }${isExact ? " active" : ""}`}
                                          onClick={() => {
                                            setMinStars(v);
                                            if (v > maxStars) setMaxStars(v);
                                          }}
                                          title={`Mínimo ${v}★`}
                                        >
                                          {v}★
                                        </button>
                                      );
                                    })}
                                  </div>
                                </div>
                                <div className="lyrics-star-range-row">
                                  <span className="lyrics-star-range-lbl">Máx</span>
                                  <div className="lyrics-star-steps">
                                    {[1, 2, 3, 4, 5].map((v) => {
                                      const isExact = maxStars === v;
                                      const inRange = v >= minStars && v <= maxStars;
                                      return (
                                        <button
                                          key={`max-${v}`}
                                          type="button"
                                          className={`lyrics-star-step-btn${
                                            inRange ? " in-range" : ""
                                          }${isExact ? " active" : ""}`}
                                          onClick={() => {
                                            setMaxStars(v);
                                            if (v < minStars) setMinStars(v);
                                          }}
                                          title={`Máximo ${v}★`}
                                        >
                                          {v}★
                                        </button>
                                      );
                                    })}
                                  </div>
                                </div>
                              </div>
                            )}
                          </div>
                        )}

                        {playsFilterEnabled && (
                          <div className="lyrics-multifilter-section">
                            <div className="lyrics-multifilter-sec-head">
                              <span>
                                {explorerMode === "albums"
                                  ? "Reproducciones del álbum (Last.fm)"
                                  : "Reproducciones (Last.fm)"}
                              </span>
                              {(minPlaysInput !== "" || maxPlaysInput !== "") && (
                                <button
                                  type="button"
                                  className="lyrics-multifilter-reset"
                                  onClick={() => {
                                    setMinPlaysInput("");
                                    setMaxPlaysInput("");
                                  }}
                                >
                                  Borrar rango
                                </button>
                              )}
                            </div>
                            <div className="lyrics-plays-inputs">
                              <label className="lyrics-plays-field">
                                <span>Mín (≥)</span>
                                <input
                                  type="number"
                                  min={0}
                                  step={1}
                                  placeholder="Sin mín"
                                  value={minPlaysInput}
                                  onChange={(e) => setMinPlaysInput(e.target.value)}
                                />
                              </label>
                              <label className="lyrics-plays-field">
                                <span>Máx (≤)</span>
                                <input
                                  type="number"
                                  min={0}
                                  step={1}
                                  placeholder="Sin máx"
                                  value={maxPlaysInput}
                                  onChange={(e) => setMaxPlaysInput(e.target.value)}
                                />
                              </label>
                            </div>
                            {playsRangeInverted && (
                              <p className="lyrics-multifilter-warn">
                                El mínimo supera al máximo.
                              </p>
                            )}
                            <div className="lyrics-plays-presets">
                              <button
                                type="button"
                                className={`lyrics-plays-preset-btn${
                                  minPlaysInput === "0" && maxPlaysInput === "0" ? " active" : ""
                                }`}
                                onClick={() => {
                                  setMinPlaysInput("0");
                                  setMaxPlaysInput("0");
                                }}
                              >
                                0 (Sin escuchar)
                              </button>
                              <button
                                type="button"
                                className={`lyrics-plays-preset-btn${
                                  minPlaysInput === "1" && maxPlaysInput === "" ? " active" : ""
                                }`}
                                onClick={() => {
                                  setMinPlaysInput("1");
                                  setMaxPlaysInput("");
                                }}
                              >
                                ≥ 1
                              </button>
                              <button
                                type="button"
                                className={`lyrics-plays-preset-btn${
                                  minPlaysInput === "10" && maxPlaysInput === "" ? " active" : ""
                                }`}
                                onClick={() => {
                                  setMinPlaysInput("10");
                                  setMaxPlaysInput("");
                                }}
                              >
                                ≥ 10
                              </button>
                              <button
                                type="button"
                                className={`lyrics-plays-preset-btn${
                                  minPlaysInput === "50" && maxPlaysInput === "" ? " active" : ""
                                }`}
                                onClick={() => {
                                  setMinPlaysInput("50");
                                  setMaxPlaysInput("");
                                }}
                              >
                                ≥ 50
                              </button>
                            </div>
                          </div>
                        )}

                        {addedDateFilterEnabled && (
                          <div className="lyrics-multifilter-section">
                            <div className="lyrics-multifilter-sec-head">
                              <span>
                                {explorerMode === "albums"
                                  ? "Fecha de añadido del álbum"
                                  : "Fecha de añadido a la librería"}
                              </span>
                              {(minAddedDateInput !== "" || maxAddedDateInput !== "") && (
                                <button
                                  type="button"
                                  className="lyrics-multifilter-reset"
                                  onClick={() => {
                                    setMinAddedDateInput("");
                                    setMaxAddedDateInput("");
                                  }}
                                >
                                  Borrar rango
                                </button>
                              )}
                            </div>
                            <div className="lyrics-plays-inputs">
                              <label className="lyrics-plays-field">
                                <span>Mín (Desde)</span>
                                <input
                                  type="date"
                                  value={minAddedDateInput}
                                  max={maxAddedDateInput || undefined}
                                  onChange={(e) => setMinAddedDateInput(e.target.value)}
                                />
                              </label>
                              <label className="lyrics-plays-field">
                                <span>Máx (Hasta)</span>
                                <input
                                  type="date"
                                  value={maxAddedDateInput}
                                  min={minAddedDateInput || undefined}
                                  onChange={(e) => setMaxAddedDateInput(e.target.value)}
                                />
                              </label>
                            </div>
                            {addedDateRangeInverted && (
                              <p className="lyrics-multifilter-warn">
                                La fecha mínima supera a la máxima.
                              </p>
                            )}
                            <div className="lyrics-plays-presets">
                              <button
                                type="button"
                                className={`lyrics-plays-preset-btn${
                                  minAddedDateInput === getDateDaysAgoYmd(30) &&
                                  maxAddedDateInput === ""
                                    ? " active"
                                    : ""
                                }`}
                                onClick={() => {
                                  setMinAddedDateInput(getDateDaysAgoYmd(30));
                                  setMaxAddedDateInput("");
                                }}
                              >
                                Últimos 30d
                              </button>
                              <button
                                type="button"
                                className={`lyrics-plays-preset-btn${
                                  minAddedDateInput === getDateDaysAgoYmd(90) &&
                                  maxAddedDateInput === ""
                                    ? " active"
                                    : ""
                                }`}
                                onClick={() => {
                                  setMinAddedDateInput(getDateDaysAgoYmd(90));
                                  setMaxAddedDateInput("");
                                }}
                              >
                                Últimos 90d
                              </button>
                              <button
                                type="button"
                                className={`lyrics-plays-preset-btn${
                                  minAddedDateInput === getDateDaysAgoYmd(365) &&
                                  maxAddedDateInput === ""
                                    ? " active"
                                    : ""
                                }`}
                                onClick={() => {
                                  setMinAddedDateInput(getDateDaysAgoYmd(365));
                                  setMaxAddedDateInput("");
                                }}
                              >
                                Último año
                              </button>
                              <button
                                type="button"
                                className={`lyrics-plays-preset-btn${
                                  minAddedDateInput === `${new Date().getFullYear()}-01-01` &&
                                  maxAddedDateInput === ""
                                    ? " active"
                                    : ""
                                }`}
                                onClick={() => {
                                  setMinAddedDateInput(`${new Date().getFullYear()}-01-01`);
                                  setMaxAddedDateInput("");
                                }}
                              >
                                Este año
                              </button>
                              <button
                                type="button"
                                className={`lyrics-plays-preset-btn${
                                  minAddedDateInput === "" && maxAddedDateInput === "2024-12-31"
                                    ? " active"
                                    : ""
                                }`}
                                onClick={() => {
                                  setMinAddedDateInput("");
                                  setMaxAddedDateInput("2024-12-31");
                                }}
                              >
                                ≤ 2024
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
              <div className="lyrics-sort-group">
                <select
                  value={activeSortBy}
                  onChange={(e) => handleSortByChange(e.target.value)}
                  title="Ordenar resultados por"
                  aria-label="Ordenar resultados por"
                >
                  {activeSortOptions.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="lyrics-sort-dir-btn"
                  onClick={handleToggleSortDir}
                  title={
                    activeSortDir === "desc"
                      ? "Orden descendente (clic para ascendente)"
                      : "Orden ascendente (clic para descendente)"
                  }
                  aria-label={
                    activeSortDir === "desc"
                      ? "Cambiar a orden ascendente"
                      : "Cambiar a orden descendente"
                  }
                >
                  {activeSortDir === "desc" ? (
                    <ArrowDownWideNarrow size={14} />
                  ) : (
                    <ArrowUpNarrowWide size={14} />
                  )}
                </button>
              </div>
            </div>

            {explorerMode === "tracks" ? (
              <div
                ref={tracksListRef}
                onScroll={handleTracksListScroll}
                className="lyrics-results-list"
                style={loadingSearch && searchResults.length > 0 ? { opacity: 0.65, transition: "opacity 120ms ease" } : undefined}
              >
                {loadingSearch && (
                  <div className="loading-inline">
                    <Loader2 size={16} className="spin" />{" "}
                    {searchResults.length > 0 ? "Actualizando resultados..." : "Consultando base de datos..."}
                  </div>
                )}
                {!loadingSearch && searchResults.length === 0 ? (
                  <div className="empty-hint">
                    No hay pistas para estos filtros. Prueba cambiar el filtro de estado a «Todos los estados» o ejecuta una captura.
                  </div>
                ) : (
                  <>
                    {searchResults.map((item) => {
                      const themeColor = resolveMacroThemeColor(
                        item.macro_theme_color,
                        item.macro_theme_id
                      );
                      const themeVars = getMacroThemeCssVars(themeColor);
                      return (
                      <div
                        key={item.id}
                        className={`lyric-track-row ${themeColor ? "has-macro-theme" : ""}`}
                        style={themeVars}
                        {...createTrackCardTriggerProps(item.title, () => handleOpenInspect(item))}
                      >
                        <div className="mts-bg-layer">
                          <BackdropArt trackId={item.id} />
                          <div className="mts-bg-scrim ltr-bg-scrim" />
                        </div>
                        <TrackArtwork
                          trackId={item.id}
                          size="sm"
                          pixelSize={60}
                          className="ltr-artwork"
                          alt={`${item.artist} — ${item.title}`}
                        />
                        <div className="ltr-main">
                        <div className="ltr-title-row">
                          <strong className="ltr-title">{item.title}</strong>
                          <span className="ltr-artist">— {item.artist}</span>
                          {item.album?.trim() && (
                            <span className="ltr-album" title={`Álbum: ${item.album}`}>
                              · {item.album}
                            </span>
                          )}
                          {item.year && item.year > 0 ? (
                            <span className="ltr-badge">{item.year}</span>
                          ) : null}
                          {renderGenreTaxonomyBadge(
                            item.macro_genre_id,
                            item.macro_genre,
                            item.clean_subgenres,
                            item.genre
                          )}
                          {item.language && (
                            <span className="ltr-badge">{item.language.toUpperCase()}</span>
                          )}
                          {item.is_synced && <span className="ltr-badge lrc">.LRC</span>}
                          <PlexStarRating
                            trackId={item.id}
                            rating={item.user_rating ?? 0}
                            size="sm"
                            showValue={false}
                            onRated={(tid, newRating) => handleTrackRated(tid, newRating)}
                          />
                          {(item.user_play_count ?? 0) > 0 && (
                            <span
                              className="ltr-badge plays"
                              title={
                                item.last_played_at
                                  ? `Última escucha: ${formatShortDate(item.last_played_at)}`
                                  : "Veces escuchada (Last.fm)"
                              }
                            >
                              {item.user_play_count}{" "}
                              {item.user_play_count === 1 ? "escucha" : "escuchas"}
                            </span>
                          )}
                          {trackSortBy === "bpm" && item.bpm > 0 && (
                            <span className="ltr-badge" title="Tempo (BPM)">
                              {Math.round(item.bpm)} BPM
                            </span>
                          )}
                          {trackSortBy === "valence" && item.lyric_valence != null && (
                            <span className="ltr-badge" title="Valencia lírica (-1 a +1)">
                              Val {item.lyric_valence >= 0 ? "+" : ""}
                              {item.lyric_valence.toFixed(2)}
                            </span>
                          )}
                          {trackSortBy === "poetic_density" && item.poetic_density != null && (
                            <span className="ltr-badge" title="Densidad poética de la letra">
                              Poesía {Math.round(item.poetic_density * 100)}%
                            </span>
                          )}
                          {trackSortBy === "duration" && item.duration_sec > 0 && (
                            <span className="ltr-badge" title="Duración">
                              {formatTrackDuration(item.duration_sec)}
                            </span>
                          )}
                          {trackSortBy === "last_played" && item.last_played_at && (
                            <span className="ltr-badge" title="Última reproducción">
                              {formatShortDate(item.last_played_at)}
                            </span>
                          )}
                          {(trackSortBy === "file_added" || addedDateFilterEnabled) &&
                            item.file_added_at && (
                              <span
                                className="ltr-badge"
                                title={`Añadida a la librería: ${formatShortDate(item.file_added_at)}`}
                              >
                                +{formatShortDate(item.file_added_at)}
                              </span>
                            )}
                          {item.macro_theme_name && (
                            <span
                              className="ltr-macro-badge"
                              style={
                                !themeColor
                                  ? {
                                      borderColor: "#38bdf8",
                                      color: "#38bdf8",
                                    }
                                  : undefined
                              }
                            >
                              <span
                                className="mts-dot-sm"
                                style={{ backgroundColor: themeColor || "#38bdf8" }}
                              />
                              {item.macro_theme_name}
                            </span>
                          )}
                        </div>
                        {item.summary && <p className="ltr-summary">{item.summary}</p>}
                        {!item.summary && item.lyrics_excerpt && (
                          <p className="ltr-excerpt">
                            {stripLrcTimestamps(item.lyrics_excerpt)}...
                          </p>
                        )}
                        <div className="ltr-tags-row">
                          {item.emotional_tone && (
                            <span className="ltr-tone">{item.emotional_tone}</span>
                          )}
                          {item.sub_topics.map((st, idx) => (
                            <span key={`${st}-${idx}`} className="subtopic-chip">
                              #{st}
                            </span>
                          ))}
                          {item.key_quote && (
                            <span className="ltr-quote">
                              <Quote size={11} /> «{item.key_quote}»
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                      );
                    })}
                    {searchResults.length > 0 && loadingMoreSearch && (
                      <div className="loading-inline lyrics-load-more-footer">
                        <Loader2 size={14} className="spin" /> Cargando más pistas ({searchResults.length} de {searchTotal})...
                      </div>
                    )}
                    {searchResults.length > 0 &&
                      !loadingMoreSearch &&
                      !hasMoreSearch &&
                      searchTotal > EXPLORER_PAGE_SIZE && (
                        <div className="lyrics-list-end-hint">
                          Mostrando las {searchResults.length} pistas
                        </div>
                      )}
                  </>
                )}
              </div>
            ) : (
              <div
                ref={albumsListRef}
                onScroll={handleAlbumsListScroll}
                className="lyrics-results-list"
              >
                {loadingAlbums && albumResults.length === 0 ? (
                  <div className="loading-inline">
                    <Loader2 size={16} className="spin" /> Cargando perfiles temáticos de álbumes...
                  </div>
                ) : albumResults.length === 0 ? (
                  <div className="empty-hint">
                    Aún no hay álbumes analizados. Pulsa «Procesar Letras y Temas IA» arriba para procesar discos completos.
                  </div>
                ) : (
                  <>
                    {albumResults.map((alb) => {
                    const albThemeColor = resolveMacroThemeColor(
                      alb.macro_theme_color,
                      alb.macro_theme_id
                    );
                    const albThemeVars = getMacroThemeCssVars(albThemeColor);
                    const openAlbumModal = () => setInspectAlbum(alb);
                    return (
                      <div
                        key={alb.id}
                        className={`lyric-track-row album-card-row is-clickable-album ${
                          albThemeColor ? "has-macro-theme" : ""
                        }`}
                        style={albThemeVars}
                        {...createTrackCardTriggerProps(
                          `${alb.album_name} de ${alb.artist_name}`,
                          openAlbumModal
                        )}
                      >
                        <div className="mts-bg-layer">
                          <BackdropArt trackId={alb.tracks[0]?.track_id} />
                          <div className="mts-bg-scrim ltr-bg-scrim" />
                        </div>
                        <div className="album-card-head">
                          <TrackArtwork
                            trackId={alb.tracks[0]?.track_id ?? null}
                            size="sm"
                            pixelSize={64}
                            className="ltr-artwork"
                            fallbackIcon="disc"
                            alt={`${alb.artist_name} — ${alb.album_name}`}
                          />
                          <div className="ltr-main">
                            <div className="ltr-title-row">
                              <strong className="ltr-title">{alb.album_name}</strong>
                              <span className="ltr-artist">— {alb.artist_name}</span>
                              {alb.year && <span className="ltr-badge">{alb.year}</span>}
                              {renderGenreTaxonomyBadge(
                                alb.macro_genre_id,
                                alb.macro_genre,
                                alb.clean_subgenres,
                                alb.genre
                              )}
                              <span className="ltr-badge">{alb.track_count} pistas</span>
                              {(alb.total_scrobbles ?? 0) > 0 && (
                                <span
                                  className="ltr-badge"
                                  title={`Reproducidas ${alb.played_tracks_count ?? 0} de ${alb.track_count} pistas (${Math.round(alb.listen_coverage_pct ?? 0)}% del álbum)`}
                                >
                                  {alb.total_scrobbles} scrobbles
                                  {alb.listen_coverage_pct
                                    ? ` (${Math.round(alb.listen_coverage_pct)}%)`
                                    : ""}
                                </span>
                              )}
                              {alb.cohesion_score !== null && alb.cohesion_score !== undefined && (
                                <span className="ltr-badge">
                                  Cohesión {Math.round(alb.cohesion_score * 100)}%
                                </span>
                              )}
                              {alb.avg_rating != null && alb.avg_rating > 0 && (
                                <span
                                  className="ltr-badge plex-stars"
                                  title={`Media en Plex sobre ${alb.rated_tracks_count ?? 0} de ${alb.track_count} pistas valoradas`}
                                >
                                  ★ {alb.avg_rating.toFixed(1)} ({alb.rated_tracks_count ?? 0}/
                                  {alb.track_count})
                                </span>
                              )}
                              {albumSortBy === "valence" && alb.album_valence != null && (
                                <span className="ltr-badge" title="Valencia lírica del álbum (-1 a +1)">
                                  Val {alb.album_valence >= 0 ? "+" : ""}
                                  {alb.album_valence.toFixed(2)}
                                </span>
                              )}
                              {albumSortBy === "last_played" && alb.last_played_at && (
                                <span className="ltr-badge" title="Última reproducción en el álbum">
                                  {formatShortDate(alb.last_played_at)}
                                </span>
                              )}
                              {(albumSortBy === "file_added" || addedDateFilterEnabled) &&
                                alb.file_added_at && (
                                  <span
                                    className="ltr-badge"
                                    title={`Añadido a la librería: ${formatShortDate(alb.file_added_at)}`}
                                  >
                                    +{formatShortDate(alb.file_added_at)}
                                  </span>
                                )}
                              {alb.macro_theme_name && (
                                <span
                                  className="ltr-macro-badge"
                                  style={
                                    !albThemeColor
                                      ? {
                                          borderColor: "#38bdf8",
                                          color: "#38bdf8",
                                        }
                                      : undefined
                                  }
                                >
                                  <span
                                    className="mts-dot-sm"
                                    style={{ backgroundColor: albThemeColor || "#38bdf8" }}
                                  />
                                  {alb.macro_theme_name}
                                  {alb.secondary_macro_theme_name
                                    ? ` + ${alb.secondary_macro_theme_name}`
                                    : ""}
                                </span>
                              )}
                            </div>
                            {alb.concept_summary && <p className="ltr-summary">{alb.concept_summary}</p>}
                            <div className="ltr-tags-row">
                              {alb.narrative_type === "story_concept" && (
                                <span className="album-narrative-kind-pill is-story">
                                  <BookOpen size={11} /> Historia Conceptual
                                </span>
                              )}
                              {alb.dominant_tone && (
                                <span className="ltr-tone">{alb.dominant_tone}</span>
                              )}
                              {alb.sub_topics.map((st, idx) => (
                                <span key={`${st}-${idx}`} className="subtopic-chip">
                                  #{st}
                                </span>
                              ))}
                            </div>
                          </div>
                          <div className="ltr-actions">
                            <span className="album-card-open-hint">
                              <BookOpen size={13} /> Historia y pistas
                            </span>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                    {loadingMoreAlbums && (
                      <div className="loading-inline lyrics-load-more-footer">
                        <Loader2 size={14} className="spin" /> Cargando más álbumes ({albumResults.length} de {albumTotal})...
                      </div>
                    )}
                    {!loadingMoreAlbums &&
                      !hasMoreAlbums &&
                      albumTotal > EXPLORER_PAGE_SIZE && (
                        <div className="lyrics-list-end-hint">
                          Mostrando los {albumResults.length} álbumes
                        </div>
                      )}
                  </>
                )}
              </div>
            )}
          </div>
        </section>

        {/* Columna Derecha: Chatbot Local RAG */}
        <aside
          className={`lyrics-chat-col${activeMacroColor ? " has-macro-theme" : ""}${
            scopeChatToMacro ? " is-macro-scoped" : ""
          }`}
          style={chatThemeStyle}
        >
          <div className="chat-panel-header">
            <div className="chat-title-wrap">
              <span className="lts-chat-icon" aria-hidden="true">
                <MessageSquare size={15} />
              </span>
              <h3>Chatbot Local RAG Lírico-Acústico</h3>
            </div>
            <div className="chat-header-actions">
              <label
                className="chk-inline"
                title={
                  selectedTopicId !== null
                    ? "Limitar consultas RAG al Sub-Tema seleccionado"
                    : "Limitar consultas RAG al Macro-Tema o Sub-Tema seleccionado"
                }
              >
                <input
                  type="checkbox"
                  checked={scopeChatToMacro}
                  onChange={(e) => setScopeChatToMacro(e.target.checked)}
                  disabled={!hasActiveThemeScope}
                />
                {selectedTopicId !== null ? "Solo sub-tema activo" : "Solo macro-tema activo"}
              </label>
              <button
                type="button"
                className={`btn-secondary-xs${sessionsDrawerOpen ? " is-active" : ""}`}
                onClick={() => setSessionsDrawerOpen((v) => !v)}
                title={activeSessionId ? "Ver historial de conversaciones" : "Abrir historial de chats"}
                aria-expanded={sessionsDrawerOpen}
              >
                <History size={12} />
                <span>Historial{chatSessions.length > 0 ? ` (${chatSessions.length})` : ""}</span>
              </button>
              <button
                type="button"
                className="btn-secondary-xs"
                onClick={() => {
                  setSessionsDrawerOpen(false);
                  handleResetChat();
                }}
                title="Nueva conversación"
              >
                <Plus size={12} />
                <span>Nuevo</span>
              </button>
              {chatLoading ? (
                <button
                  type="button"
                  className="btn-secondary-xs"
                  onClick={stopChatStream}
                  title="Detener generación en curso"
                >
                  <Square size={11} />
                  <span>Detener</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="btn-secondary-xs btn-chat-reset"
                  onClick={handleResetChat}
                  disabled={chatTurns.length <= 1}
                  title="Reiniciar conversación"
                >
                  <RotateCcw size={12} />
                  <span>Reiniciar</span>
                </button>
              )}
            </div>
          </div>

          <ChatSessionsDrawer
            open={sessionsDrawerOpen}
            onClose={() => setSessionsDrawerOpen(false)}
          />

          <div className="chat-model-bar">
            <span
              className={`probe-dot ${isLlmReady ? "ok" : "off"}`}
              title={settings?.ollama_base_url || ollamaUrlInput}
            >
              {isLlmReady
                ? `● ${formatLlmEndpointBadge(settings?.ollama_base_url || ollamaUrlInput, llmHostContext)}`
                : `○ ${formatLlmEndpointBadge(settings?.ollama_base_url || ollamaUrlInput, llmHostContext)} offline`}
            </span>
            <div className="chat-model-select-wrap">
              <select
                value={
                  savedLlmEndpoints.find((ep) =>
                    isSameLlmEndpoint(ep.url, settings?.ollama_base_url || ollamaUrlInput)
                  )?.url || "__custom__"
                }
                onChange={(e) => {
                  if (e.target.value !== "__custom__") {
                    void handleSwitchLlmEndpoint(e.target.value);
                  }
                }}
                disabled={chatLoading || refreshingModels}
                title="Cambiar rápidamente entre servidor local y servidor LAN"
                className="chat-endpoint-select"
              >
                {savedLlmEndpoints.map((ep) => (
                  <option key={ep.url} value={ep.url}>
                    {ep.label}
                  </option>
                ))}
                {!savedLlmEndpoints.some((ep) =>
                  isSameLlmEndpoint(ep.url, settings?.ollama_base_url || ollamaUrlInput)
                ) && (
                  <option value="__custom__">
                    {formatLlmEndpointBadge(settings?.ollama_base_url || ollamaUrlInput, llmHostContext)}
                  </option>
                )}
              </select>
              <select
                value={ollamaModelInput}
                onChange={(e) => handleServerModelChange(e.target.value)}
                disabled={
                  chatLoading || (settings?.ollama_available_models?.length ?? 0) === 0
                }
                title="Modelo de LM Studio / Ollama para el chat lateral"
              >
                {renderModelSelectOptions(
                  settings?.ollama_available_models,
                  ollamaModelInput,
                  "Sin modelos detectados"
                )}
              </select>
              <button
                type="button"
                className="btn-secondary-xs"
                onClick={() => loadSettingsAndStatus(true)}
                disabled={refreshingModels || chatLoading}
                title="Detectar modelos en LM Studio / Ollama"
              >
                <RefreshCw size={13} className={refreshingModels ? "spin" : ""} />
              </button>
            </div>
          </div>

          {!isLlmReady && (
            <div
              className="chat-offline-warning"
              style={{
                margin: "0.35rem 0.65rem",
                padding: "0.55rem 0.75rem",
                borderRadius: "8px",
                background: "rgba(239, 68, 68, 0.14)",
                border: "1px solid rgba(239, 68, 68, 0.38)",
                color: "#fecaca",
                fontSize: "0.78rem",
                lineHeight: 1.4,
              }}
            >
              <strong>LM Studio requerido:</strong> No hay un servidor LLM activo con modelo cargado.
              Inicia el servidor en LM Studio (<code>{settings?.ollama_base_url || ollamaUrlInput || "http://localhost:1234/v1"}</code>) y pulsa actualizar para activar el chat.
            </div>
          )}

          <div
            className={`chat-quick-prompts-wrap ${hasUserAsked ? "collapsed" : ""}`}
            aria-hidden={hasUserAsked}
          >
            <div className="chat-quick-prompts-head">
              <span>
                <Sparkles size={12} /> Sugerencias dinámicas de tu colección
              </span>
              <button
                type="button"
                className="btn-quick-refresh"
                onClick={loadInitialSuggestions}
                disabled={loadingInitialPrompts || chatLoading || hasUserAsked}
                tabIndex={hasUserAsked ? -1 : 0}
                title="Rotar las 6 sugerencias dinámicas"
              >
                <RefreshCw size={11} className={loadingInitialPrompts ? "spin" : ""} />
                <span>Otras ideas</span>
              </button>
            </div>
            <div className="chat-quick-prompts">
              {initialPrompts.slice(0, 6).map((qp) => (
                <button
                  key={qp}
                  type="button"
                  className="quick-prompt-chip"
                  onClick={() => handleSendChat(qp)}
                  disabled={chatLoading || hasUserAsked || !isLlmReady}
                  tabIndex={hasUserAsked ? -1 : 0}
                >
                  {qp}
                </button>
              ))}
            </div>
          </div>

          <div
            ref={chatScrollRef}
            className="chat-messages-scroll"
            onScroll={handleChatScroll}
          >
            {chatTurns.map((turn) => (
              <ChatTurnBubble
                key={turn.id}
                turn={turn}
                isExpanded={expandedMatchedByTurn[turn.id] ?? (turn.matchedTracks?.length === 1)}
                onToggleExpanded={handleToggleTurnMatched}
                onOpenInspect={handleOpenInspect}
                onRateTrack={handleTrackRated}
              />
            ))}
            {chatLoading && !chatTurns.some((t) => t.isStreaming) && (
              <div className="chat-bubble assistant">
                <div className="loading-inline">
                  <Loader2 size={15} className="spin" /> Agente consultando vectores neuronales E5, CLAP 512D y base de datos...
                </div>
              </div>
            )}
          </div>

          {(followupLoading || followupPrompts.length > 0) && (
            <div className="chat-followup-section">
              <div className="chat-followup-header">
                <Sparkles size={12} />
                <span>
                  {followupLoading
                    ? "Generando 2 preguntas de seguimiento con contexto..."
                    : "Seguir explorando"}
                </span>
              </div>
              {followupLoading ? (
                <div className="chat-followup-loading">
                  <Loader2 size={13} className="spin" />
                  <span>Analizando artistas, álbumes y temáticas de la respuesta...</span>
                </div>
              ) : (
                <div className="chat-followup-grid">
                  {followupPrompts.slice(0, 2).map((fq) => (
                    <button
                      key={fq}
                      type="button"
                      className="followup-prompt-chip"
                      onClick={() => handleSendChat(fq)}
                      disabled={chatLoading || !isLlmReady}
                    >
                      {fq}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          <form
            className="chat-input-form"
            onSubmit={(e) => {
              e.preventDefault();
              handleSendChat();
            }}
          >
            <textarea
              ref={chatInputRef}
              rows={2}
              value={chatInput}
              disabled={!isLlmReady}
              onChange={(e) => setChatInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleSendChat();
                }
              }}
              placeholder={
                isLlmReady
                  ? "Pregunta sobre temáticas, versos, sonido/timbre o cruces con BPM, Camelot, energía..."
                  : "Inicia el servidor local en LM Studio para escribir aquí..."
              }
            />
            <button
              type="submit"
              className="btn-chat-send"
              disabled={chatLoading || !chatInput.trim() || !isLlmReady}
              title={!isLlmReady ? "Inicia LM Studio para enviar consultas" : "Enviar"}
            >
              <Send size={16} />
            </button>
          </form>
        </aside>
      </div>

      {/* Modal Inspector Rápido de Letra Completa */}
      {inspectTrack && (
        <div
          className="lyrics-modal-backdrop"
          onClick={() => {
            setInspectTrack(null);
            setEditingManualLyrics(false);
          }}
        >
          <div
            className={`lyrics-modal-card ${modalMacroColor ? "has-macro-theme" : ""}`}
            style={modalThemeVars}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mts-bg-layer">
              <BackdropArt
                trackId={inspectTrack.id}
                size="md"
                className="lyrics-modal-bg-art"
              />
              <div className="mts-bg-scrim lyrics-modal-bg-scrim" />
            </div>
            {modalMacroColor && <div className="lyrics-modal-accent-bar" />}
            <div className="lyrics-modal-head">
              <div className="lyrics-modal-head-main">
                <TrackArtwork
                  trackId={inspectTrack.id}
                  size="md"
                  pixelSize={60}
                  clickablePreview={true}
                  alt={`${inspectTrack.artist} — ${inspectTrack.title}`}
                  caption={`${inspectTrack.artist} — ${inspectTrack.title}`}
                />
                <div style={{ minWidth: 0 }}>
                  <h3>
                    {inspectTrack.artist} — {inspectTrack.title}
                  </h3>
                  <div className="lyrics-modal-meta-row">
                    <span className="ltr-badge">
                      {formatLyricsSourceLabel(inspectDetail?.source || inspectTrack.source)}
                    </span>
                    <span className="ltr-badge">
                      {(inspectDetail?.language || inspectTrack.language || "N/A").toUpperCase()}
                    </span>
                    {inspectDetail?.is_synced && <span className="ltr-badge lrc">.LRC</span>}
                    {renderGenreTaxonomyBadge(
                      inspectDetail?.macro_genre_id ?? inspectTrack.macro_genre_id,
                      inspectDetail?.macro_genre ?? inspectTrack.macro_genre,
                      inspectDetail?.clean_subgenres ?? inspectTrack.clean_subgenres,
                      inspectDetail?.genre ?? inspectTrack.genre
                    )}
                    {modalMacroName && (
                      <span
                        className="ltr-macro-badge"
                        style={
                          !modalMacroColor
                            ? { borderColor: "#38bdf8", color: "#38bdf8" }
                            : undefined
                        }
                      >
                        <span
                          className="mts-dot-sm"
                          style={{ backgroundColor: modalMacroColor || "#38bdf8" }}
                        />
                        {modalMacroName}
                      </span>
                    )}
                  </div>
                  <div style={{ marginTop: "0.35rem" }}>
                    <PlexStarRating
                      trackId={inspectTrack.id}
                      rating={inspectTrack.user_rating ?? 0}
                      size="sm"
                      showSyncHint={true}
                      onRated={(tid, newRating) => handleTrackRated(tid, newRating)}
                    />
                  </div>
                </div>
              </div>
              <button
                type="button"
                className="lyrics-modal-close-btn"
                onClick={() => {
                  setInspectTrack(null);
                  setEditingManualLyrics(false);
                }}
                aria-label="Cerrar"
              >
                <X size={18} />
              </button>
            </div>
            <div className="lyrics-modal-body">
              <section className="inspector-section inspector-player-section lyrics-modal-player">
                <TrackAudioPlayer
                  trackId={inspectTrack.id}
                  isDemo={false}
                  title={inspectTrack.title}
                  artist={inspectTrack.artist}
                  fallbackDurationSec={inspectTrack.duration_sec ?? 0}
                />
              </section>
              {inspectError && (
                <div className="lyrics-feedback-banner">
                  <span>{inspectError}</span>
                  <button type="button" onClick={() => setInspectError("")}>
                    <X size={14} />
                  </button>
                </div>
              )}
              {loadingInspect ? (
                <div className="loading-inline">Cargando letra completa...</div>
              ) : (
                <>
                  {hasModalThemeCard && inspectDetail && (
                    <div className="inspector-theme-card lyrics-modal-theme-card">
                      {inspectDetail.summary && (
                        <p className="theme-summary">{inspectDetail.summary}</p>
                      )}
                      {(inspectDetail.emotional_tone || inspectDetail.sub_topics.length > 0) && (
                        <div className="ltr-tags-row">
                          {inspectDetail.emotional_tone && (
                            <span className="ltr-tone">{inspectDetail.emotional_tone}</span>
                          )}
                          {inspectDetail.sub_topics.map((st, idx) => (
                            <span key={`${st}-${idx}`} className="subtopic-chip">
                              #{st}
                            </span>
                          ))}
                        </div>
                      )}
                      {inspectDetail.key_quote && (
                        <div className="mts-quote lyrics-modal-quote">
                          <Quote size={12} />
                          <span>«{inspectDetail.key_quote}»</span>
                        </div>
                      )}
                      {(inspectDetail.lyric_valence != null ||
                        inspectDetail.poetic_density != null) && (
                        <div className="lyrics-modal-metrics-foot">
                          {inspectDetail.lyric_valence != null && (
                            <ValenceMeter value={inspectDetail.lyric_valence} />
                          )}
                          {inspectDetail.poetic_density != null && (
                            <span
                              className="mts-poetic-mini"
                              title="Densidad poética de la letra"
                            >
                              Poesía {Math.round(inspectDetail.poetic_density * 100)}%
                            </span>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                  {inspectDetail?.album_profile && (
                    <div
                      className={`inspector-theme-card album-context-card ${
                        modalAlbumColor ? "has-macro-theme" : ""
                      }`}
                      style={getMacroThemeCssVars(modalAlbumColor)}
                    >
                      <div className="theme-metrics-pills">
                        <span className="theme-tone-pill">
                          Álbum: {inspectDetail.album_profile.album_name}
                          {inspectDetail.album_profile.track_order > 0
                            ? ` (Pista ${inspectDetail.album_profile.track_order}/${inspectDetail.album_profile.track_count})`
                            : ""}
                        </span>
                        {inspectDetail.album_profile.cohesion_score !== null &&
                          inspectDetail.album_profile.cohesion_score !== undefined && (
                            <span className="theme-num-pill">
                              Cohesión: {(inspectDetail.album_profile.cohesion_score * 100).toFixed(0)}%
                            </span>
                          )}
                      </div>
                      {inspectDetail.album_profile.role_in_album && (
                        <p className="theme-summary">
                          <strong>Rol en el álbum:</strong> {inspectDetail.album_profile.role_in_album}
                        </p>
                      )}
                      {inspectDetail.album_profile.concept_summary && (
                        <p className="theme-summary" style={{ opacity: 0.85 }}>
                          {inspectDetail.album_profile.concept_summary}
                        </p>
                      )}
                      {inspectDetail.album_profile.album_id > 0 && (
                        <div style={{ marginTop: "0.25rem" }}>
                          <button
                            type="button"
                            className="btn-secondary-xs"
                            onClick={async () => {
                              const targetAlbumId = inspectDetail.album_profile!.album_id;
                              const cached = albumResults.find((a) => a.id === targetAlbumId);
                              if (cached) {
                                setInspectTrack(null);
                                setEditingManualLyrics(false);
                                setInspectAlbum(cached);
                                return;
                              }
                              try {
                                const fetched = await apiClient.getLyricAlbumById(targetAlbumId);
                                setInspectTrack(null);
                                setEditingManualLyrics(false);
                                setInspectAlbum(fetched);
                              } catch (err) {
                                setInspectError(
                                  err instanceof Error
                                    ? err.message
                                    : "No se pudo abrir el perfil completo del álbum."
                                );
                              }
                            }}
                          >
                            <BookOpen size={12} /> Abrir historia completa del álbum
                          </button>
                        </div>
                      )}
                    </div>
                  )}
                  {editingManualLyrics ? (
                    <ManualLyricsEditor
                      trackId={inspectTrack.id}
                      artist={inspectTrack.artist}
                      title={inspectTrack.title}
                      initialPlainLyrics={inspectDetail?.plain_lyrics}
                      initialSyncedLrc={inspectDetail?.synced_lrc}
                      canAnalyzeLlm={isLlmReady}
                      llmBackend={llmBackendChoice}
                      llmModelName={selectedModelOverride}
                      onSaved={(updated, analyzedWithLlm, warningMessage) => {
                        setInspectDetail(updated);
                        setEditingManualLyrics(false);
                        setInspectError(warningMessage || "");
                        setFeedbackBanner(
                          warningMessage
                            ? warningMessage
                            : analyzedWithLlm
                              ? "Letra manual guardada y analizada con IA."
                              : updated.lyrics_status === "instrumental"
                                ? "Pista marcada como instrumental."
                                : "Letra guardada manualmente."
                        );
                        loadOverview();
                        runSearch();
                      }}
                      onCancel={() => setEditingManualLyrics(false)}
                    />
                  ) : (
                    <>
                      <pre className="modal-lyrics-pre">
                        {stripLrcTimestamps(
                          inspectDetail?.plain_lyrics || inspectDetail?.synced_lrc || ""
                        ) || "Sin letra capturada para esta pista."}
                      </pre>
                      {!inspectDetail?.plain_lyrics && !inspectDetail?.synced_lrc && (
                        <div className="manual-empty-cta">
                          <button
                            type="button"
                            className="btn-primary-sm"
                            onClick={() => setEditingManualLyrics(true)}
                          >
                            <Edit3 size={14} /> Buscar en Genius / Pegar letra manualmente
                          </button>
                        </div>
                      )}
                    </>
                  )}
                </>
              )}
            </div>
            <div className="lyrics-modal-foot">
              <button
                type="button"
                className="btn-secondary"
                disabled={loadingInspect}
                onClick={() => setEditingManualLyrics((v) => !v)}
              >
                <Edit3 size={14} /> {editingManualLyrics ? "Ver letra" : "Editar / Pegar letra"}
              </button>
              <button
                type="button"
                className="btn-secondary"
                disabled={loadingInspect}
                onClick={async () => {
                  if (!inspectTrack) return;
                  setLoadingInspect(true);
                  setInspectError("");
                  try {
                    const d = await apiClient.captureSingleTrackLyrics(inspectTrack.id);
                    setInspectDetail(d);
                    loadOverview();
                    runSearch();
                  } catch (err) {
                    const msg =
                      err instanceof Error ? err.message : "Error al re-capturar la letra.";
                    setInspectError(msg);
                    setFeedbackBanner(msg);
                  } finally {
                    setLoadingInspect(false);
                  }
                }}
              >
                <Search size={14} /> Re-capturar letra
              </button>
              <button
                type="button"
                className="btn-secondary"
                disabled={loadingInspect || !isLlmReady}
                title={isLlmReady ? "Re-analizar esta pista con el LLM" : "Requiere LM Studio activo"}
                onClick={async () => {
                  if (!inspectTrack) return;
                  setLoadingInspect(true);
                  setInspectError("");
                  try {
                    const d = await apiClient.analyzeSingleTrackLyrics(
                      inspectTrack.id,
                      llmBackendChoice,
                      selectedModelOverride
                    );
                    setInspectDetail(d);
                    loadOverview();
                    runSearch();
                  } catch (err) {
                    const msg =
                      err instanceof Error ? err.message : "Error al analizar la letra con IA.";
                    setInspectError(msg);
                    setFeedbackBanner(msg);
                  } finally {
                    setLoadingInspect(false);
                  }
                }}
              >
                <Brain size={14} /> Analizar con IA
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Modal Inspector Integral de Álbum (Historia + Reproductor + Letras de Canciones) */}
      {inspectAlbum && (
        <AlbumInspectorModal
          album={inspectAlbum}
          isLlmReady={isLlmReady}
          llmBackendChoice={llmBackendChoice}
          selectedModelOverride={selectedModelOverride}
          llmStatus={llmStatus}
          onClose={() => setInspectAlbum(null)}
          onAlbumUpdated={(updated) => {
            setInspectAlbum(updated);
            setAlbumResults((prev) =>
              prev.map((item) => (item.id === updated.id ? updated : item))
            );
            loadOverview();
          }}
          onLyricsLlmUpdated={(st) => setLlmStatus(st)}
          onTrackRated={(tid, nextRating) => handleTrackRated(tid, nextRating)}
          onAskChatbotAboutAlbum={(prompt) => handleSendChat(prompt)}
          onFeedback={(msg) => setFeedbackBanner(msg)}
        />
      )}
    </div>
  );
};
