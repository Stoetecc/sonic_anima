import React, { useEffect, useMemo, useState } from "react";
import {
  Brain,
  Check,
  ClipboardPaste,
  ExternalLink,
  Loader2,
  Save,
  Sparkles,
  VolumeX,
} from "lucide-react";
import { apiClient } from "../../api/client";
import { GeniusLookupResponse, TrackLyricsDetailResponse } from "../../types";
import { cleanGeniusPastedLyrics, hasGeniusNoise } from "../../utils/lyrics";

interface ManualLyricsEditorProps {
  trackId: number;
  artist: string;
  title: string;
  initialPlainLyrics?: string;
  initialSyncedLrc?: string;
  canAnalyzeLlm?: boolean;
  llmBackend?: string;
  llmModelName?: string;
  compact?: boolean;
  onSaved: (
    detail: TrackLyricsDetailResponse,
    analyzedWithLlm: boolean,
    warningMessage?: string
  ) => void;
  onCancel: () => void;
}

const LRC_DETECT_RE = /\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]/g;

export const ManualLyricsEditor: React.FC<ManualLyricsEditorProps> = ({
  trackId,
  artist,
  title,
  initialPlainLyrics = "",
  initialSyncedLrc = "",
  canAnalyzeLlm = true,
  llmBackend = "auto",
  llmModelName,
  compact = false,
  onSaved,
  onCancel,
}) => {
  const [text, setText] = useState<string>(initialSyncedLrc || initialPlainLyrics || "");
  const [cleanGeniusNoise, setCleanGeniusNoise] = useState<boolean>(true);
  const [embedInFile, setEmbedInFile] = useState<boolean>(true);
  const [saveSidecar, setSaveSidecar] = useState<boolean>(false);
  const [saving, setSaving] = useState<boolean>(false);
  const [savingAndAnalyzing, setSavingAndAnalyzing] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string>("");
  const [infoMsg, setInfoMsg] = useState<string>("");
  const [geniusLookup, setGeniusLookup] = useState<GeniusLookupResponse | null>(null);
  const [loadingGenius, setLoadingGenius] = useState<boolean>(false);

  const fallbackGeniusSearchUrl = useMemo(() => {
    const q = `${artist} ${title}`.trim();
    return `https://genius.com/search?q=${encodeURIComponent(q)}`;
  }, [artist, title]);

  const googleSearchUrl = useMemo(() => {
    const q = `${artist} ${title} lyrics`.trim();
    return `https://www.google.com/search?q=${encodeURIComponent(q)}`;
  }, [artist, title]);

  useEffect(() => {
    setText(initialSyncedLrc || initialPlainLyrics || "");
    setErrorMsg("");
    setInfoMsg("");
  }, [trackId, initialPlainLyrics, initialSyncedLrc]);

  useEffect(() => {
    let cancelled = false;
    setLoadingGenius(true);
    setGeniusLookup(null);
    apiClient
      .lookupTrackGenius(trackId)
      .then((res) => {
        if (!cancelled) {
          setGeniusLookup(res);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setGeniusLookup(null);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoadingGenius(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [trackId]);

  const lineCount = useMemo(() => {
    if (!text.trim()) return 0;
    return text.split(/\r?\n/).filter((ln) => ln.trim().length > 0).length;
  }, [text]);

  const isLrcDetected = useMemo(() => {
    const matches = text.match(LRC_DETECT_RE);
    return Boolean(matches && matches.length >= 2);
  }, [text]);

  const handlePasteFromClipboard = async () => {
    setErrorMsg("");
    setInfoMsg("");
    if (!navigator.clipboard?.readText) {
      setInfoMsg("Pulsa Ctrl+V dentro del cuadro de texto para pegar la letra.");
      return;
    }
    try {
      const clip = await navigator.clipboard.readText();
      if (!clip || !clip.trim()) {
        setErrorMsg("El portapapeles está vacío.");
        return;
      }
      const next = cleanGeniusNoise ? cleanGeniusPastedLyrics(clip) : clip.trim();
      setText(next);
      setInfoMsg(
        cleanGeniusNoise && hasGeniusNoise(clip)
          ? "Letra pegada y limpiada automáticamente (ruido de Genius eliminado)."
          : "Letra pegada desde el portapapeles."
      );
    } catch {
      setInfoMsg("Permiso de portapapeles denegado; haz clic en el cuadro y pulsa Ctrl+V.");
    }
  };

  const handleTextareaPaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    if (!cleanGeniusNoise) return;
    const pasted = e.clipboardData?.getData("text/plain") || "";
    if (!pasted || !hasGeniusNoise(pasted)) return;
    e.preventDefault();
    const cleaned = cleanGeniusPastedLyrics(pasted);
    const el = e.currentTarget;
    const start = el.selectionStart ?? text.length;
    const end = el.selectionEnd ?? text.length;
    const updated =
      start === 0 && end === text.length
        ? cleaned
        : `${text.slice(0, start)}${cleaned}${text.slice(end)}`;
    setText(updated);
    setInfoMsg("Ruido de Genius limpiado automáticamente al pegar.");
  };

  const handleCleanCurrent = () => {
    setErrorMsg("");
    const cleaned = cleanGeniusPastedLyrics(text);
    setText(cleaned);
    setInfoMsg("Texto limpiado de cabeceras y anuncios de Genius.");
  };

  const handleSave = async (analyzeAfter: boolean) => {
    setErrorMsg("");
    setInfoMsg("");
    const trimmed = text.trim();
    if (trimmed.length < 10) {
      setErrorMsg("Pega o escribe al menos una estrofa (mínimo 10 caracteres).");
      return;
    }
    try {
      if (analyzeAfter) {
        setSavingAndAnalyzing(true);
      } else {
        setSaving(true);
      }
      const saved = await apiClient.saveManualTrackLyrics(trackId, {
        lyrics_text: text,
        clean_genius_noise: cleanGeniusNoise,
        save_sidecar: saveSidecar,
        embed_in_file: embedInFile,
        mark_instrumental: false,
      });
      const embedWarn = saved.embed_warning?.trim() || "";
      if (analyzeAfter) {
        try {
          const analyzed = await apiClient.analyzeSingleTrackLyrics(
            trackId,
            llmBackend || "auto",
            llmModelName
          );
          onSaved(analyzed, true, embedWarn || undefined);
          return;
        } catch (llmErr) {
          const msg =
            llmErr instanceof Error ? llmErr.message : "Error al analizar la letra con IA.";
          const warning = embedWarn
            ? `${embedWarn} Además, falló el análisis IA: ${msg}`
            : `Letra guardada, pero falló el análisis IA: ${msg}`;
          setErrorMsg(warning);
          onSaved(saved, false, warning);
          return;
        }
      }
      onSaved(saved, false, embedWarn || undefined);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Error al guardar la letra manual.");
    } finally {
      setSaving(false);
      setSavingAndAnalyzing(false);
    }
  };

  const handleMarkInstrumental = async () => {
    setErrorMsg("");
    setInfoMsg("");
    try {
      setSaving(true);
      const saved = await apiClient.saveManualTrackLyrics(trackId, {
        lyrics_text: "",
        embed_in_file: false,
        mark_instrumental: true,
      });
      onSaved(saved, false);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Error marcando pista como instrumental.");
    } finally {
      setSaving(false);
    }
  };

  const busy = saving || savingAndAnalyzing;
  const geniusHref = geniusLookup?.genius_url || fallbackGeniusSearchUrl;

  return (
    <div className={`manual-lyrics-editor ${compact ? "is-compact" : ""}`}>
      <div className="manual-genius-bar">
        <div className="manual-genius-info">
          {loadingGenius ? (
            <span className="manual-genius-status">
              <Loader2 size={13} className="spin" /> Buscando en Genius API...
            </span>
          ) : geniusLookup?.matched ? (
            <span className="manual-genius-status is-matched">
              <Check size={13} /> Encontrada en Genius:{" "}
              <strong>
                {geniusLookup.genius_artist} — {geniusLookup.genius_title}
              </strong>
            </span>
          ) : (
            <span className="manual-genius-status">
              Abre Genius en tu navegador, copia la letra y pégala abajo:
            </span>
          )}
        </div>
        <div className="manual-genius-links">
          <a
            href={geniusHref}
            target="_blank"
            rel="noopener noreferrer"
            className="btn-genius-link"
          >
            <ExternalLink size={13} />
            {geniusLookup?.matched ? "Abrir letra en Genius" : "Buscar en Genius"}
          </a>
          <a
            href={googleSearchUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="btn-genius-link secondary"
            title="Buscar letra en Google"
          >
            <ExternalLink size={12} /> Google
          </a>
        </div>
      </div>

      <div className="manual-editor-toolbar">
        <div className="manual-toolbar-btns">
          <button
            type="button"
            className="btn-secondary-xs"
            onClick={handlePasteFromClipboard}
            disabled={busy}
            title="Leer del portapapeles y limpiar ruido de Genius"
          >
            <ClipboardPaste size={13} /> Pegar y limpiar
          </button>
          <button
            type="button"
            className="btn-secondary-xs"
            onClick={handleCleanCurrent}
            disabled={busy || !text.trim()}
            title="Eliminar cabeceras Contributors/Translations y anuncios Embed"
          >
            <Sparkles size={13} /> Limpiar ruido Genius
          </button>
        </div>
        <div className="manual-editor-counters">
          {isLrcDetected && <span className="ltr-badge lrc">.LRC detectado</span>}
          <span>{lineCount} líneas</span>
        </div>
      </div>

      <textarea
        className="manual-lyrics-textarea"
        rows={compact ? 8 : 13}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onPaste={handleTextareaPaste}
        disabled={busy}
        placeholder="Pega aquí la letra copiada de Genius, una web externa o formato .LRC con marcas [mm:ss.xx]..."
      />

      <div className="manual-editor-options">
        <label className="chk-inline">
          <input
            type="checkbox"
            checked={cleanGeniusNoise}
            onChange={(e) => setCleanGeniusNoise(e.target.checked)}
            disabled={busy}
          />
          Limpiar cabeceras/anuncios de Genius al guardar o pegar
        </label>
        <label
          className="chk-inline"
          title="Incrusta la letra en el archivo original (FLAC: LYRICS/SYNCEDLYRICS; MP3: ID3v2.3 USLT). Los archivos WAV se omiten automáticamente."
        >
          <input
            type="checkbox"
            checked={embedInFile}
            onChange={(e) => setEmbedInFile(e.target.checked)}
            disabled={busy}
          />
          Escribir letra en los metadatos del archivo (FLAC / MP3)
        </label>
        <label
          className="chk-inline"
          title="Guarda también un archivo .txt (o .lrc) junto al archivo de audio en disco/NAS"
        >
          <input
            type="checkbox"
            checked={saveSidecar}
            onChange={(e) => setSaveSidecar(e.target.checked)}
            disabled={busy}
          />
          Guardar archivo .txt / .lrc junto al audio
        </label>
      </div>

      {infoMsg && <div className="manual-editor-msg info">{infoMsg}</div>}
      {errorMsg && <div className="manual-editor-msg error">{errorMsg}</div>}

      <div className="manual-editor-actions">
        <button type="button" className="btn-secondary" onClick={onCancel} disabled={busy}>
          Cancelar
        </button>
        <button
          type="button"
          className="btn-secondary"
          onClick={handleMarkInstrumental}
          disabled={busy}
          title="Marcar explícitamente esta pista como instrumental"
        >
          <VolumeX size={14} /> Marcar Instrumental
        </button>
        <button
          type="button"
          className="btn-primary-sm"
          onClick={() => handleSave(false)}
          disabled={busy || text.trim().length < 10}
        >
          {saving ? <Loader2 size={14} className="spin" /> : <Save size={14} />}
          {saving ? "Guardando..." : "Guardar letra"}
        </button>
        <button
          type="button"
          className="btn-primary-sm purple"
          onClick={() => handleSave(true)}
          disabled={busy || !canAnalyzeLlm || text.trim().length < 10}
          title={
            canAnalyzeLlm
              ? "Guarda la letra manual y extrae macro-tema y sub-temas con LLM local"
              : "Inicia LM Studio / Ollama para analizar automáticamente"
          }
        >
          {savingAndAnalyzing ? <Loader2 size={14} className="spin" /> : <Brain size={14} />}
          {savingAndAnalyzing ? "Analizando IA..." : "Guardar y Analizar IA"}
        </button>
      </div>
    </div>
  );
};
