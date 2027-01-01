const LRC_TIME_TAG_RE = /\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]/g;
const LRC_INLINE_TIME_TAG_RE = /<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>/g;
const LRC_META_TAG_RE = /^\[(ar|ti|al|au|length|by|offset|re|ve|tool):.*\]$/i;

/**
 * Elimina marcas de tiempo LRC (`[mm:ss.xx]`, `<mm:ss.xx>`) y cabeceras de metadatos,
 * conservando los saltos de estrofa intencionales.
 */
export function stripLrcTimestamps(text: string): string {
  if (!text) return "";
  const lines: string[] = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      if (lines.length > 0 && lines[lines.length - 1] !== "") {
        lines.push("");
      }
      continue;
    }
    if (LRC_META_TAG_RE.test(trimmed)) {
      continue;
    }
    const cleaned = trimmed
      .replace(LRC_TIME_TAG_RE, "")
      .replace(LRC_INLINE_TIME_TAG_RE, "")
      .trim();
    if (cleaned) {
      lines.push(cleaned);
    }
  }
  while (lines.length > 0 && lines[lines.length - 1] === "") {
    lines.pop();
  }
  return lines.join("\n").trim();
}

const GENIUS_CONTRIBUTORS_RE = /^\s*\d+\s*contributors?\b.*$/i;
const GENIUS_TRANSLATIONS_RE = /^\s*translations?\b.*$/i;
const GENIUS_HEADER_LYRICS_RE = /^.{1,120}\blyrics\s*$/i;
const GENIUS_YOU_MIGHT_LIKE_RE = /^\s*you\s+might\s+also\s+like\s*$/i;
const GENIUS_SEE_LIVE_RE = /^\s*see\s+.+?\s+live(?:\s*get\s+tickets\s+as\s+low\s+as\s+\$\d+.*)?\s*$/i;
const GENIUS_GET_TICKETS_RE = /^\s*get\s+tickets\s+as\s+low\s+as\s+\$\d+.*$/i;
const GENIUS_READ_MORE_RE = /^\s*(?:\.\.\.|…)?\s*read\s+more\s*$/i;
const GENIUS_EMBED_LINE_RE = /^\s*(?:\d+\s*)?embed\s*$/i;
const GENIUS_TRAILING_EMBED_RE = /(?:\d+\s*Embed|(?<![a-zA-Z])Embed)\s*$/;
const GENIUS_INLINE_LIVE_TICKETS_RE = /See\s+.+?\s+Live\s*Get\s+tickets\s+as\s+low\s+as\s+\$\d+[^\n]*/gi;

const GENIUS_TRANSLATION_LANGS = new Set([
  "english",
  "español",
  "spanish",
  "français",
  "french",
  "deutsch",
  "german",
  "italiano",
  "italian",
  "português",
  "portuguese",
  "türkçe",
  "turkish",
  "polski",
  "nederlands",
  "svenska",
  "русский",
  "日本語",
  "한국어",
  "中文",
  "العربية",
  "हिन्दी",
  "romanization",
]);

/**
 * Detecta si un bloque de texto pegado contiene cabeceras o banners de Genius.
 */
export function hasGeniusNoise(rawText: string): boolean {
  if (!rawText) return false;
  if (GENIUS_TRAILING_EMBED_RE.test(rawText.trim())) return true;
  if (GENIUS_INLINE_LIVE_TICKETS_RE.test(rawText)) return true;
  GENIUS_INLINE_LIVE_TICKETS_RE.lastIndex = 0;
  for (const rawLine of rawText.split(/\r?\n/)) {
    const ln = rawLine.trim();
    if (
      GENIUS_CONTRIBUTORS_RE.test(ln) ||
      GENIUS_YOU_MIGHT_LIKE_RE.test(ln) ||
      GENIUS_SEE_LIVE_RE.test(ln) ||
      GENIUS_GET_TICKETS_RE.test(ln) ||
      GENIUS_EMBED_LINE_RE.test(ln)
    ) {
      return true;
    }
  }
  return false;
}

/**
 * Limpia automáticamente cabeceras ("Contributors", "Translations", "... Lyrics", "Read More")
 * y anuncios incrustados ("You might also like", "See ... Live", "12Embed") al pegar desde Genius.
 */
export function cleanGeniusPastedLyrics(rawText: string): string {
  if (!rawText) return "";
  let text = rawText.replace(/\r\n/g, "\n").replace(/\r/g, "\n").trim();
  if (!text) return "";

  text = text.replace(GENIUS_INLINE_LIVE_TICKETS_RE, "");
  const rawLines = text.split("\n");
  const cleanedLines: string[] = [];
  let nonEmptySeen = 0;
  let inTranslationsBlock = false;
  let headerActive = true;

  for (const rawLine of rawLines) {
    const ln = rawLine.trim();
    if (!ln) {
      inTranslationsBlock = false;
      if (cleanedLines.length > 0 && cleanedLines[cleanedLines.length - 1] !== "") {
        cleanedLines.push("");
      }
      continue;
    }

    nonEmptySeen += 1;
    if (ln.startsWith("[") && ln.endsWith("]")) {
      headerActive = false;
      inTranslationsBlock = false;
    }

    if (GENIUS_CONTRIBUTORS_RE.test(ln)) {
      inTranslationsBlock = false;
      continue;
    }
    if (GENIUS_TRANSLATIONS_RE.test(ln)) {
      inTranslationsBlock = true;
      continue;
    }
    if (inTranslationsBlock && GENIUS_TRANSLATION_LANGS.has(ln.toLowerCase())) {
      continue;
    }
    inTranslationsBlock = false;

    if (headerActive && nonEmptySeen <= 5) {
      if (GENIUS_HEADER_LYRICS_RE.test(ln)) {
        continue;
      }
      if (
        ln.endsWith("… Read More") ||
        ln.endsWith("... Read More") ||
        GENIUS_READ_MORE_RE.test(ln)
      ) {
        continue;
      }
    }

    if (GENIUS_YOU_MIGHT_LIKE_RE.test(ln)) continue;
    if (GENIUS_SEE_LIVE_RE.test(ln) || GENIUS_GET_TICKETS_RE.test(ln)) continue;
    if (GENIUS_READ_MORE_RE.test(ln) || GENIUS_EMBED_LINE_RE.test(ln)) continue;

    if (cleanedLines.length > 0 || nonEmptySeen > 3) {
      headerActive = false;
    }
    cleanedLines.push(rawLine.replace(/\s+$/, ""));
  }

  return cleanedLines
    .join("\n")
    .trim()
    .replace(GENIUS_TRAILING_EMBED_RE, "")
    .trim()
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

export function formatLyricsSourceLabel(source?: string | null): string {
  const s = (source || "").trim().toLowerCase();
  switch (s) {
    case "manual":
      return "Manual";
    case "manual_instrumental":
      return "Manual (Inst.)";
    case "local_lrc":
      return ".LRC local";
    case "local_txt":
      return ".TXT local";
    case "embedded_tag":
      return "Tag embebido";
    case "lrclib":
      return "LRCLIB";
    case "lyrics_ovh":
      return "Lyrics.ovh";
    case "instrumental_tag":
    case "instrumental_dsp":
    case "local_instrumental":
    case "lrclib_instrumental":
      return "Instrumental";
    default:
      return source?.trim() || "Sin fuente";
  }
}
