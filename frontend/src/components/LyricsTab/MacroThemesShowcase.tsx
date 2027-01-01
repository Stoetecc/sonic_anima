import React, { useEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, Database, Music2, Quote } from "lucide-react";
import { apiClient } from "../../api/client";
import { TrackArtwork } from "../common/TrackArtwork";
import {
  CANONICAL_LYRIC_THEMES,
  LyricsDatabaseTrackItem,
  LyricsMacroQuoteSample,
  LyricsMacroThemeStat,
  LyricsMacroTopicRef,
  LyricsTopicClusterItem,
} from "../../types";
import {
  BackdropArt,
  ValenceMeter,
  describeValence,
  hexToRgba,
} from "./macroThemeVisuals";
import "./MacroThemesShowcase.css";

export interface MacroThemesShowcaseProps {
  macroThemes: LyricsMacroThemeStat[];
  allTopics: LyricsTopicClusterItem[];
  selectedMacroThemeId: number | null;
  selectedTopicId: number | null;
  onSelectMacroTheme: (macroThemeId: number | null) => void;
  onSelectSubTopic: (macroThemeId: number, topicId: number) => void;
  onScrollToResults: () => void;
}

type ThemeSortMode = "volume" | "darkest" | "brightest" | "poetic";

interface FallbackEnrichment {
  artworkTrackIds: number[];
  topArtists: string[];
  sampleQuotes: LyricsMacroQuoteSample[];
  hydrated: boolean;
}

const MINORITY_THRESHOLD = 250;

function formatPct(count: number, total: number): string {
  if (total <= 0 || count <= 0) return "0%";
  const pct = (count / total) * 100;
  if (pct < 0.1) return "<0.1%";
  if (pct < 10) return `${pct.toFixed(1)}%`;
  return `${Math.round(pct)}%`;
}

function sortThemesList(list: LyricsMacroThemeStat[], mode: ThemeSortMode): LyricsMacroThemeStat[] {
  const copy = [...list];
  if (mode === "darkest") {
    return copy.sort((a, b) => a.avg_valence - b.avg_valence || b.track_count - a.track_count);
  }
  if (mode === "brightest") {
    return copy.sort((a, b) => b.avg_valence - a.avg_valence || b.track_count - a.track_count);
  }
  if (mode === "poetic") {
    return copy.sort(
      (a, b) => b.avg_poetic_density - a.avg_poetic_density || b.track_count - a.track_count
    );
  }
  return copy.sort((a, b) => b.track_count - a.track_count || a.id - b.id);
}

function computeFallbackFromTracks(items: LyricsDatabaseTrackItem[]): FallbackEnrichment {
  const artworkTrackIds: number[] = [];
  const seenAlbumKeys = new Set<string>();
  const seenArtistKeys = new Set<string>();

  for (const tr of items) {
    if (artworkTrackIds.length >= 3) break;
    const artNorm = (tr.artist || "").trim().toLowerCase();
    const albNorm = (tr.album || "").trim().toLowerCase();
    const key = albNorm ? `${artNorm}::${albNorm}` : `${artNorm}::${tr.id}`;
    if (!seenAlbumKeys.has(key) && !seenArtistKeys.has(artNorm)) {
      seenAlbumKeys.add(key);
      if (artNorm) seenArtistKeys.add(artNorm);
      artworkTrackIds.push(tr.id);
    }
  }
  if (artworkTrackIds.length < 3) {
    for (const tr of items) {
      if (artworkTrackIds.length >= 3) break;
      if (!artworkTrackIds.includes(tr.id)) {
        const artNorm = (tr.artist || "").trim().toLowerCase();
        const albNorm = (tr.album || "").trim().toLowerCase();
        const key = albNorm ? `${artNorm}::${albNorm}` : `${artNorm}::${tr.id}`;
        if (!seenAlbumKeys.has(key) || artworkTrackIds.length === 0) {
          seenAlbumKeys.add(key);
          artworkTrackIds.push(tr.id);
        }
      }
    }
  }
  if (artworkTrackIds.length < 3) {
    for (const tr of items) {
      if (artworkTrackIds.length >= 3) break;
      if (!artworkTrackIds.includes(tr.id)) artworkTrackIds.push(tr.id);
    }
  }

  const artistScores = new Map<string, { display: string; score: number }>();
  for (const tr of items) {
    const raw = (tr.artist || "").trim();
    if (!raw) continue;
    const key = raw.toLowerCase();
    const weight = Math.max(1, (tr.user_play_count ?? 0) + 1);
    const prev = artistScores.get(key);
    if (prev) {
      prev.score += weight;
    } else {
      artistScores.set(key, { display: raw, score: weight });
    }
  }
  const topArtists = Array.from(artistScores.values())
    .sort((a, b) => b.score - a.score)
    .slice(0, 3)
    .map((x) => x.display);

  const sampleQuotes: LyricsMacroQuoteSample[] = [];
  const seenQuoteTexts = new Set<string>();
  for (const tr of items) {
    const q = (tr.key_quote || "").trim();
    if (!q) continue;
    const norm = q.toLowerCase();
    if (seenQuoteTexts.has(norm)) continue;
    seenQuoteTexts.add(norm);
    sampleQuotes.push({ text: q, artist: tr.artist, title: tr.title });
    if (sampleQuotes.length >= 10) break;
  }

  return {
    artworkTrackIds,
    topArtists,
    sampleQuotes,
    hydrated: true,
  };
}

/** Pila solapada de portadas reales para dar identidad musical a cada tarjeta. */
const ArtworkStack: React.FC<{
  trackIds: number[];
  size?: number;
  accentColor: string;
}> = ({ trackIds, size = 34, accentColor }) => {
  if (!trackIds || trackIds.length === 0) {
    return (
      <div
        className="mts-art-placeholder"
        style={{
          width: `${size}px`,
          height: `${size}px`,
          borderColor: hexToRgba(accentColor, 0.45),
          background: hexToRgba(accentColor, 0.14),
        }}
      >
        <Music2 size={Math.max(13, Math.round(size * 0.45))} style={{ color: accentColor }} />
      </div>
    );
  }

  return (
    <div className="mts-art-stack" style={{ height: `${size}px` }}>
      {trackIds.slice(0, 3).map((tid, idx) => (
        <div
          key={tid}
          className="mts-art-stack-item"
          style={{
            marginLeft: idx === 0 ? 0 : `-${Math.round(size * 0.34)}px`,
            zIndex: 3 - idx,
            borderColor: idx === 0 ? hexToRgba(accentColor, 0.65) : "rgba(15, 23, 42, 0.9)",
          }}
        >
          <TrackArtwork trackId={tid} size="sm" pixelSize={size} alt="Portada representativa" />
        </div>
      ))}
    </div>
  );
};

/** Cita rotatoria modo constelación: transiciona con difuminado cuando recibe su tick. */
const RotatingQuote: React.FC<{
  quotes: LyricsMacroQuoteSample[];
  fallbackDesc: string;
  rotateTick: number;
}> = ({ quotes, fallbackDesc, rotateTick }) => {
  const [index, setIndex] = useState<number>(0);
  const [isFading, setIsFading] = useState<boolean>(false);

  const count = quotes.length;

  useEffect(() => {
    setIndex(0);
    setIsFading(false);
  }, [count, quotes[0]?.text]);

  useEffect(() => {
    if (rotateTick === 0 || count <= 1) return;
    if (typeof document !== "undefined" && document.hidden) return;

    setIsFading(true);
    const fadeTimer = setTimeout(() => {
      setIndex((prev) => {
        if (count <= 1) return 0;
        let next = Math.floor(Math.random() * count);
        if (next === prev) {
          next = (prev + 1 + Math.floor(Math.random() * (count - 1))) % count;
        }
        return next;
      });
      setIsFading(false);
    }, 320);

    return () => clearTimeout(fadeTimer);
  }, [rotateTick, count]);

  if (count === 0) {
    return <p className="mts-desc-fallback">{fallbackDesc}</p>;
  }

  const activeQuote = quotes[index % count] ?? quotes[0];

  return (
    <div
      className="mts-quote"
      title={`«${activeQuote.text}» — ${activeQuote.artist}${
        activeQuote.title ? ` (${activeQuote.title})` : ""
      }`}
    >
      <Quote size={11} />
      <span className={`mts-quote-text ${isFading ? "is-fading" : ""}`}>
        «{activeQuote.text}» — <strong>{activeQuote.artist}</strong>
      </span>
    </div>
  );
};

/**
 * Tarjetas con Alma Musical para los 19 Macro-Temas Canónicos:
 * collages de portadas, artistas insignia, citas representativas, barra de peso,
 * medidor emocional, sub-temas clicables y agrupación limpia de minoritarios.
 */
export const MacroThemesShowcase: React.FC<MacroThemesShowcaseProps> = ({
  macroThemes,
  allTopics,
  selectedMacroThemeId,
  selectedTopicId,
  onSelectMacroTheme,
  onSelectSubTopic,
  onScrollToResults,
}) => {
  const [sortMode, setSortMode] = useState<ThemeSortMode>("volume");
  const [groupMinorities, setGroupMinorities] = useState<boolean>(true);
  const [quoteTickById, setQuoteTickById] = useState<Record<number, number>>({});
  const [fallbackEnrich, setFallbackEnrich] = useState<Record<number, FallbackEnrichment>>({});
  const [cachedTopicsByMacro, setCachedTopicsByMacro] = useState<
    Record<number, LyricsMacroTopicRef[]>
  >({});

  const isMountedRef = useRef<boolean>(true);
  const attemptedIdsRef = useRef<Set<number>>(new Set());
  const rotatableIdsRef = useRef<number[]>([]);
  const lastRotatedIdRef = useRef<number | null>(null);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  // Rotación constelación: 1 tarjeta aleatoria distinta cada 6 segundos
  useEffect(() => {
    const iv = setInterval(() => {
      if (typeof document !== "undefined" && document.hidden) return;
      const pool = rotatableIdsRef.current;
      if (pool.length === 0) return;

      const lastId = lastRotatedIdRef.current;
      const candidates = pool.length > 1 ? pool.filter((id) => id !== lastId) : pool;
      const pickedId = candidates[Math.floor(Math.random() * candidates.length)];
      lastRotatedIdRef.current = pickedId;

      setQuoteTickById((prev) => ({
        ...prev,
        [pickedId]: (prev[pickedId] ?? 0) + 1,
      }));
    }, 6000);
    return () => clearInterval(iv);
  }, []);

  // Cachear sub-temas por macro-tema para fallback si aún no llegan embebidos desde backend
  useEffect(() => {
    if (!allTopics || allTopics.length === 0) return;
    setCachedTopicsByMacro((prev) => {
      const next = { ...prev };
      const grouped = new Map<number, LyricsMacroTopicRef[]>();
      for (const tp of allTopics) {
        if (tp.macro_theme_id == null) continue;
        const arr = grouped.get(tp.macro_theme_id) ?? [];
        arr.push({ id: tp.id, name: tp.name, track_count: tp.track_count });
        grouped.set(tp.macro_theme_id, arr);
      }
      for (const [mid, arr] of grouped) {
        arr.sort((a, b) => b.track_count - a.track_count || a.id - b.id);
        next[mid] = arr.slice(0, 6);
      }
      return next;
    });
  }, [allTopics]);

  // Hidratación de respaldo si el backend aún no incluye artwork_track_ids o sample_quotes
  useEffect(() => {
    const missing = sortThemesList(macroThemes, "volume").filter(
      (mt) =>
        mt.track_count > 0 &&
        (mt.artwork_track_ids === undefined || mt.sample_quotes === undefined) &&
        !attemptedIdsRef.current.has(mt.id)
    );
    if (missing.length === 0) return;

    const controller = new AbortController();
    let cursor = 0;
    const workerCount = Math.min(4, missing.length);

    const runWorker = async () => {
      while (cursor < missing.length && !controller.signal.aborted) {
        const mt = missing[cursor++];
        attemptedIdsRef.current.add(mt.id);
        try {
          const res = await apiClient.searchLyricsDatabase(
            {
              macro_theme_id: mt.id,
              sort_by: "plays",
              sort_dir: "desc",
              limit: 20,
              offset: 0,
            },
            { signal: controller.signal }
          );
          if (controller.signal.aborted || !isMountedRef.current) return;
          const computed = computeFallbackFromTracks(res.items);
          setFallbackEnrich((prev) => ({ ...prev, [mt.id]: computed }));
        } catch (err) {
          if (err instanceof DOMException && err.name === "AbortError") return;
          if (!controller.signal.aborted && isMountedRef.current) {
            setFallbackEnrich((prev) => ({
              ...prev,
              [mt.id]: {
                artworkTrackIds: [],
                topArtists: [],
                sampleQuotes: [],
                hydrated: true,
              },
            }));
          }
        }
      }
    };

    void Promise.all(Array.from({ length: workerCount }, () => runWorker()));
    return () => {
      controller.abort();
      // Si se abortó antes de terminar, permitir reintento en siguiente render
      for (const mt of missing) {
        if (!fallbackEnrich[mt.id]?.hydrated) {
          attemptedIdsRef.current.delete(mt.id);
        }
      }
    };
  }, [macroThemes, fallbackEnrich]);

  const sortedThemes = useMemo(() => sortThemesList(macroThemes, sortMode), [macroThemes, sortMode]);

  const totalTracks = useMemo(
    () => macroThemes.reduce((acc, t) => acc + Math.max(0, t.track_count), 0),
    [macroThemes]
  );

  const maxCount = useMemo(
    () => Math.max(1, ...macroThemes.map((t) => t.track_count)),
    [macroThemes]
  );

  const hasMinorities = useMemo(
    () => sortedThemes.some((t) => t.track_count < MINORITY_THRESHOLD),
    [sortedThemes]
  );

  const primaryThemes = useMemo(
    () =>
      groupMinorities && hasMinorities
        ? sortedThemes.filter((t) => t.track_count >= MINORITY_THRESHOLD)
        : sortedThemes,
    [sortedThemes, groupMinorities, hasMinorities]
  );

  const minorityThemes = useMemo(
    () =>
      groupMinorities && hasMinorities
        ? sortedThemes.filter((t) => t.track_count < MINORITY_THRESHOLD)
        : [],
    [sortedThemes, groupMinorities, hasMinorities]
  );

  useEffect(() => {
    rotatableIdsRef.current = primaryThemes
      .filter((mt) => {
        const quotes =
          mt.sample_quotes !== undefined
            ? mt.sample_quotes
            : fallbackEnrich[mt.id]?.sampleQuotes ?? [];
        return quotes.length > 1;
      })
      .map((mt) => mt.id);
  }, [primaryThemes, fallbackEnrich]);

  const resolveThemeSoul = (mt: LyricsMacroThemeStat) => {
    const hasBackendArtwork = mt.artwork_track_ids !== undefined;
    const hasBackendQuotes = mt.sample_quotes !== undefined;
    const fb = fallbackEnrich[mt.id];

    const artworkTrackIds = hasBackendArtwork
      ? mt.artwork_track_ids ?? []
      : fb?.artworkTrackIds ?? [];
    const topArtists = hasBackendArtwork ? mt.top_artists ?? [] : fb?.topArtists ?? [];
    const sampleQuotes = hasBackendQuotes
      ? mt.sample_quotes ?? []
      : fb?.sampleQuotes && fb.sampleQuotes.length > 0
        ? fb.sampleQuotes
        : mt.sample_quote
          ? [mt.sample_quote]
          : [];
    const hydrated = hasBackendArtwork || Boolean(fb?.hydrated) || mt.track_count === 0;

    let topicItems: LyricsMacroTopicRef[] = [];
    if (mt.top_topic_items && mt.top_topic_items.length > 0) {
      topicItems = mt.top_topic_items;
    } else if (cachedTopicsByMacro[mt.id]?.length) {
      topicItems = cachedTopicsByMacro[mt.id];
    } else if (mt.top_topics.length > 0) {
      topicItems = mt.top_topics.map((name, idx) => ({
        id: -(idx + 1),
        name,
        track_count: 0,
      }));
    }

    return { artworkTrackIds, topArtists, sampleQuotes, hydrated, topicItems };
  };

  return (
    <div className="explorer-block mts-explorer-block">
      <div className="mts-header-row">
        <div className="mts-title-group">
          <h3>
            <Database size={16} /> {macroThemes.length || CANONICAL_LYRIC_THEMES.length} Macro-Temas
            Canónicos
          </h3>
          {totalTracks > 0 && (
            <span className="mts-total-pill">
              {totalTracks.toLocaleString("es-ES")} analizadas
            </span>
          )}
        </div>

        <div className="mts-controls-row">
          {(selectedMacroThemeId !== null || selectedTopicId !== null) && (
            <>
              <button
                type="button"
                className="mts-action-link"
                onClick={onScrollToResults}
                title="Bajar directamente a las canciones o álbumes filtrados"
              >
                <ArrowDown size={12} /> Ver resultados
              </button>
              <button
                type="button"
                className="btn-link-clear"
                onClick={() => onSelectMacroTheme(null)}
              >
                Ver todos
              </button>
            </>
          )}

          {hasMinorities && (
            <label
              className="mts-toggle-chk"
              title={`Agrupa los temas con menos de ${MINORITY_THRESHOLD} pistas en una franja compacta`}
            >
              <input
                type="checkbox"
                checked={groupMinorities}
                onChange={(e) => setGroupMinorities(e.target.checked)}
              />
              <span>Agrupar minoritarios (&lt;{MINORITY_THRESHOLD})</span>
            </label>
          )}

          <select
            className="mts-sort-select"
            value={sortMode}
            onChange={(e) => setSortMode(e.target.value as ThemeSortMode)}
            aria-label="Ordenar Macro-Temas"
          >
            <option value="volume">Orden: Volumen</option>
            <option value="darkest">Orden: Más oscuros</option>
            <option value="brightest">Orden: Más luminosos</option>
            <option value="poetic">Orden: Más poéticos</option>
          </select>
        </div>
      </div>

      {/* Cuadrícula principal de tarjetas con alma musical */}
      <div className="mts-grid">
        {primaryThemes.map((mt) => {
          const isSel = selectedMacroThemeId === mt.id;
          const weightPct =
            mt.track_count > 0 ? Math.max(3, Math.round((mt.track_count / maxCount) * 100)) : 0;
          const { artworkTrackIds, topArtists, sampleQuotes, hydrated, topicItems } =
            resolveThemeSoul(mt);

          return (
            <article
              key={mt.id}
              className={`mts-card ${isSel ? "active" : ""}`}
              style={{
                borderColor: isSel ? mt.color_hex : hexToRgba(mt.color_hex, 0.28),
              }}
              title={mt.description}
              onClick={() => onSelectMacroTheme(isSel ? null : mt.id)}
            >
              {/* Fondo atmosférico con portada difuminada */}
              <div className="mts-bg-layer">
                <BackdropArt trackId={artworkTrackIds[0]} />
                <div
                  className="mts-bg-scrim"
                  style={{
                    background: `radial-gradient(circle at 88% 10%, ${hexToRgba(
                      mt.color_hex,
                      isSel ? 0.3 : 0.22
                    )}, rgba(11, 17, 30, 0.93) 62%)`,
                  }}
                />
              </div>

              <div className="mts-card-inner">
                <div className="mts-card-head">
                  <ArtworkStack
                    trackIds={artworkTrackIds}
                    size={34}
                    accentColor={mt.color_hex}
                  />
                  <div className="mts-title-col">
                    <div className="mts-title-line">
                      <span className="mts-dot" style={{ backgroundColor: mt.color_hex }} />
                      <h4 title={mt.name}>{mt.name}</h4>
                    </div>
                    <div className="mts-substats">
                      <strong>{mt.track_count.toLocaleString("es-ES")}</strong> canciones ·{" "}
                      <span>{formatPct(mt.track_count, totalTracks)} del total</span>
                    </div>
                  </div>
                </div>

                {/* Barra de peso proporcional */}
                <div
                  className="mts-weight-bar-bg"
                  title={`Peso relativo: ${weightPct}% respecto al tema líder`}
                >
                  <div
                    className="mts-weight-bar-fill"
                    style={{ width: `${weightPct}%`, backgroundColor: mt.color_hex }}
                  />
                </div>

                {/* Artistas insignia */}
                <div className="mts-artists-line">
                  <Music2 size={13} style={{ color: mt.color_hex }} />
                  {hydrated ? (
                    <span title={topArtists.join(" · ")}>
                      {topArtists.length > 0
                        ? topArtists.slice(0, 3).join(" · ")
                        : "Sin pistas analizadas aún"}
                    </span>
                  ) : (
                    <span className="mts-skeleton-line" />
                  )}
                </div>

                {/* Máx. 3 sub-temas clicables teñidos en el color del macro-tema */}
                {topicItems.length > 0 && (
                  <div className="mts-pill-wrap">
                    {topicItems.slice(0, 3).map((tp) => {
                      const isTopicSel = tp.id > 0 && selectedTopicId === tp.id;
                      const isClickable = tp.id > 0;
                      return (
                        <button
                          key={`${tp.id}-${tp.name}`}
                          type="button"
                          disabled={!isClickable}
                          className={`mts-topic-btn ${isTopicSel ? "active" : ""}`}
                          style={{
                            borderColor: hexToRgba(mt.color_hex, isTopicSel ? 0.92 : 0.34),
                            backgroundColor: hexToRgba(mt.color_hex, isTopicSel ? 0.28 : 0.1),
                          }}
                          title={
                            isClickable
                              ? `Filtrar pistas de "${tp.name}" (${tp.track_count})`
                              : tp.name
                          }
                          onClick={(e) => {
                            e.stopPropagation();
                            if (isClickable) {
                              onSelectSubTopic(mt.id, tp.id);
                            }
                          }}
                        >
                          {tp.name}
                        </button>
                      );
                    })}
                  </div>
                )}

                {/* Cita emblemática rotatoria modo constelación (1 aleatoria cada 6 s) */}
                <RotatingQuote
                  quotes={sampleQuotes}
                  fallbackDesc={mt.description}
                  rotateTick={quoteTickById[mt.id] ?? 0}
                />

                {/* Pie limpio con medidor emocional, poesía y botón 3D sutil */}
                <div className="mts-card-foot">
                  <ValenceMeter value={mt.avg_valence} />
                  <div className="mts-foot-right">
                    <span className="mts-poetic-mini" title="Densidad poética media">
                      Poesía {Math.round(mt.avg_poetic_density * 100)}%
                    </span>
                  </div>
                </div>
              </div>
            </article>
          );
        })}
      </div>

      {/* Franja compacta de temas minoritarios (<250 pistas) */}
      {minorityThemes.length > 0 && (
        <div className="mts-minority-wrap">
          <div className="mts-tier-label">
            <span>
              Temas minoritarios (&lt;{MINORITY_THRESHOLD} pistas · {minorityThemes.length} temas)
            </span>
          </div>
          <div className="mts-minority-strip">
            {minorityThemes.map((mt) => {
              const isSel = selectedMacroThemeId === mt.id;
              const { artworkTrackIds } = resolveThemeSoul(mt);
              const valInfo = describeValence(mt.avg_valence);

              return (
                <div
                  key={mt.id}
                  className={`mts-minority-chip ${isSel ? "active" : ""}`}
                  style={{
                    borderColor: isSel ? mt.color_hex : hexToRgba(mt.color_hex, 0.34),
                  }}
                  title={mt.description}
                  onClick={() => onSelectMacroTheme(isSel ? null : mt.id)}
                >
                  <TrackArtwork
                    trackId={artworkTrackIds[0]}
                    size="sm"
                    pixelSize={28}
                    alt={mt.name}
                  />
                  <div className="mts-minority-info">
                    <span className="mts-minority-name">
                      <span className="mts-dot-sm" style={{ backgroundColor: mt.color_hex }} />
                      {mt.name}
                    </span>
                    <span className="mts-minority-sub">
                      {mt.track_count} pistas ·{" "}
                      <span style={{ color: valInfo.color }}>{valInfo.label}</span>
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
