"""Motor neuronal GPU compartido para RAG semántico (E5), Cross-Encoder Reranking y Proyección CLAP Centrada."""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
import unicodedata
from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import CLAP_EMBEDDING_DIM, MODEL_CACHE_DIR

logger = logging.getLogger(__name__)

E5_MODEL_ID = "intfloat/multilingual-e5-base"
E5_EMBEDDING_DIM = 768
RERANKER_MODEL_ID = "BAAI/bge-reranker-v2-m3"
MAX_LYRIC_STANZA_CHUNKS = 6

_E5_LOCK = threading.Lock()
_E5_STATE: Dict[str, Any] = {
    "model": None,
    "tokenizer": None,
    "device": None,
    "fp16": False,
    "error": None,
}

_RERANKER_LOCK = threading.Lock()
_RERANKER_STATE: Dict[str, Any] = {
    "model": None,
    "tokenizer": None,
    "device": None,
    "fp16": False,
    "error": None,
}

_PREWARM_LOCK = threading.Lock()
_PREWARM_STATE: Dict[str, Any] = {
    "running": False,
}

_QUERY_E5_CACHE_LOCK = threading.Lock()
_QUERY_E5_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_QUERY_E5_CACHE_MAX = 128

_STRUCTURAL_LYRIC_HEADER_RE = re.compile(
    r"^\s*\[(?:verse|chorus|bridge|intro|outro|pre-chorus|post-chorus|hook|refrain|solo|instrumental|estribillo|verso|puente)[^\]]*\]\s*$",
    re.IGNORECASE,
)


def _strip_accents_lower(text: str) -> str:
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower().strip()


_RAG_AUTO_VRAM_THRESHOLD_GB = 16.0


def _detect_torch_device() -> Tuple[Any, bool]:
    import torch

    pref = (os.getenv("SONIC_ANIMA_RAG_DEVICE", "auto") or "auto").strip().lower()
    if pref == "cpu":
        logger.info("RAG neuronal fijado en CPU por SONIC_ANIMA_RAG_DEVICE=cpu.")
        return torch.device("cpu"), False

    if not torch.cuda.is_available():
        return torch.device("cpu"), False

    if pref in ("cuda", "gpu"):
        return torch.device("cuda"), True

    # Modo "auto": reservar VRAM completa cuando la GPU tiene < 16 GB (coexistencia con LM Studio)
    try:
        props = torch.cuda.get_device_properties(0)
        total_vram_gb = float(getattr(props, "total_memory", 0)) / (1024.0 ** 3)
        if 0.0 < total_vram_gb < _RAG_AUTO_VRAM_THRESHOLD_GB:
            logger.info(
                "GPU detectada con %.1f GB VRAM (< %.0f GB): RAG neuronal (E5 + Reranker) correrá en CPU "
                "para reservar la VRAM a LM Studio. Usa SONIC_ANIMA_RAG_DEVICE=cuda para forzar GPU.",
                total_vram_gb,
                _RAG_AUTO_VRAM_THRESHOLD_GB,
            )
            return torch.device("cpu"), False
    except Exception as exc:
        logger.debug("No se pudo inspeccionar VRAM total para RAG auto-device: %s", exc)

    return torch.device("cuda"), True


def _load_hf_with_cache(loader_fn: Any, model_id: str, **kwargs: Any) -> Any:
    cache_dir = str(MODEL_CACHE_DIR)
    try:
        return loader_fn.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            local_files_only=True,
            **kwargs,
        )
    except Exception:
        return loader_fn.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            **kwargs,
        )


def _load_hf_with_fp16(loader_fn: Any, model_id: str, use_cuda: bool) -> Any:
    import torch

    if not use_cuda:
        try:
            return _load_hf_with_cache(loader_fn, model_id, low_cpu_mem_usage=True)
        except (TypeError, ImportError):
            return _load_hf_with_cache(loader_fn, model_id)
    for extra in (
        {"dtype": torch.float16, "low_cpu_mem_usage": True},
        {"torch_dtype": torch.float16, "low_cpu_mem_usage": True},
        {"dtype": torch.float16},
        {"torch_dtype": torch.float16},
    ):
        try:
            return _load_hf_with_cache(loader_fn, model_id, **extra)
        except (TypeError, ImportError):
            continue
    return _load_hf_with_cache(loader_fn, model_id)


def ensure_e5_loaded() -> Dict[str, Any]:
    """Carga perezosamente intfloat/multilingual-e5-base (768D) en GPU CUDA FP16 (o CPU)."""
    if _E5_STATE["model"] is not None and _E5_STATE["tokenizer"] is not None:
        return {
            "loaded": True,
            "model_id": E5_MODEL_ID,
            "device": str(_E5_STATE["device"]),
            "fp16": bool(_E5_STATE["fp16"]),
            "error": None,
        }

    with _E5_LOCK:
        if _E5_STATE["model"] is not None and _E5_STATE["tokenizer"] is not None:
            return {
                "loaded": True,
                "model_id": E5_MODEL_ID,
                "device": str(_E5_STATE["device"]),
                "fp16": bool(_E5_STATE["fp16"]),
                "error": None,
            }
        try:
            from transformers import AutoModel, AutoTokenizer

            device, use_cuda = _detect_torch_device()
            tokenizer = _load_hf_with_cache(AutoTokenizer, E5_MODEL_ID)
            model = _load_hf_with_fp16(AutoModel, E5_MODEL_ID, use_cuda)
            model = model.to(device)
            model.eval()
            _E5_STATE["tokenizer"] = tokenizer
            _E5_STATE["model"] = model
            _E5_STATE["device"] = device
            _E5_STATE["fp16"] = use_cuda
            _E5_STATE["error"] = None
            logger.info("E5 loaded: %s on %s (fp16=%s)", E5_MODEL_ID, device, use_cuda)
            return {
                "loaded": True,
                "model_id": E5_MODEL_ID,
                "device": str(device),
                "fp16": use_cuda,
                "error": None,
            }
        except Exception as exc:
            _E5_STATE["error"] = str(exc)
            logger.error("Error loading %s: %s", E5_MODEL_ID, exc)
            return {
                "loaded": False,
                "model_id": E5_MODEL_ID,
                "device": "cpu",
                "fp16": False,
                "error": str(exc),
            }


def ensure_reranker_loaded() -> Dict[str, Any]:
    """Carga perezosamente BAAI/bge-reranker-v2-m3 en GPU CUDA FP16 (o CPU)."""
    if _RERANKER_STATE["model"] is not None and _RERANKER_STATE["tokenizer"] is not None:
        return {
            "loaded": True,
            "model_id": RERANKER_MODEL_ID,
            "device": str(_RERANKER_STATE["device"]),
            "fp16": bool(_RERANKER_STATE["fp16"]),
            "error": None,
        }

    with _RERANKER_LOCK:
        if _RERANKER_STATE["model"] is not None and _RERANKER_STATE["tokenizer"] is not None:
            return {
                "loaded": True,
                "model_id": RERANKER_MODEL_ID,
                "device": str(_RERANKER_STATE["device"]),
                "fp16": bool(_RERANKER_STATE["fp16"]),
                "error": None,
            }
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            device, use_cuda = _detect_torch_device()
            tokenizer = _load_hf_with_cache(AutoTokenizer, RERANKER_MODEL_ID)
            model = _load_hf_with_fp16(
                AutoModelForSequenceClassification, RERANKER_MODEL_ID, use_cuda
            )
            model = model.to(device)
            model.eval()
            _RERANKER_STATE["tokenizer"] = tokenizer
            _RERANKER_STATE["model"] = model
            _RERANKER_STATE["device"] = device
            _RERANKER_STATE["fp16"] = use_cuda
            _RERANKER_STATE["error"] = None
            logger.info("Reranker loaded: %s on %s (fp16=%s)", RERANKER_MODEL_ID, device, use_cuda)
            return {
                "loaded": True,
                "model_id": RERANKER_MODEL_ID,
                "device": str(device),
                "fp16": use_cuda,
                "error": None,
            }
        except Exception as exc:
            _RERANKER_STATE["error"] = str(exc)
            logger.error("Error loading %s: %s", RERANKER_MODEL_ID, exc)
            return {
                "loaded": False,
                "model_id": RERANKER_MODEL_ID,
                "device": "cpu",
                "fp16": False,
                "error": str(exc),
            }


def schedule_neural_rag_prewarm(
    include_e5: bool = True,
    include_reranker: bool = True,
) -> bool:
    """Precarga en segundo plano (no bloqueante) los modelos neuronales del chatbot (E5 y Reranker)."""
    if os.getenv("SONIC_ANIMA_DISABLE_RAG_PREWARM", "").strip().lower() in ("1", "true", "yes"):
        return False
    if os.getenv("PYTEST_CURRENT_TEST") or "pytest" in sys.modules:
        return False

    need_e5 = bool(include_e5) and (_E5_STATE["model"] is None or _E5_STATE["tokenizer"] is None)
    need_reranker = bool(include_reranker) and (
        _RERANKER_STATE["model"] is None or _RERANKER_STATE["tokenizer"] is None
    )
    if not need_e5 and not need_reranker:
        return False

    with _PREWARM_LOCK:
        if _PREWARM_STATE["running"]:
            return False
        _PREWARM_STATE["running"] = True

    def _worker() -> None:
        t0 = time.perf_counter()
        loaded_parts: List[str] = []
        try:
            if include_e5 and (_E5_STATE["model"] is None or _E5_STATE["tokenizer"] is None):
                st_e5 = ensure_e5_loaded()
                if st_e5.get("loaded"):
                    loaded_parts.append(f"E5({st_e5.get('device')})")
            if include_reranker and (_RERANKER_STATE["model"] is None or _RERANKER_STATE["tokenizer"] is None):
                st_rr = ensure_reranker_loaded()
                if st_rr.get("loaded"):
                    loaded_parts.append(f"Reranker({st_rr.get('device')})")
            if loaded_parts:
                logger.info(
                    "Precarga neuronal RAG completada en %.1fs: %s",
                    time.perf_counter() - t0,
                    ", ".join(loaded_parts),
                )
        except Exception as exc:
            logger.warning("Error durante la precarga neuronal RAG en segundo plano: %s", exc)
        finally:
            with _PREWARM_LOCK:
                _PREWARM_STATE["running"] = False

    thread = threading.Thread(target=_worker, name="neural-rag-prewarm", daemon=True)
    thread.start()
    return True


def get_neural_rag_status() -> Dict[str, Any]:
    """Devuelve el estado de los modelos neuronales cargados para el RAG."""
    return {
        "e5_model_id": E5_MODEL_ID,
        "e5_loaded": _E5_STATE["model"] is not None,
        "e5_device": str(_E5_STATE["device"]) if _E5_STATE["device"] is not None else "unloaded",
        "e5_error": _E5_STATE["error"],
        "reranker_model_id": RERANKER_MODEL_ID,
        "reranker_loaded": _RERANKER_STATE["model"] is not None,
        "reranker_device": str(_RERANKER_STATE["device"]) if _RERANKER_STATE["device"] is not None else "unloaded",
        "reranker_error": _RERANKER_STATE["error"],
        "prewarm_in_progress": bool(_PREWARM_STATE["running"]),
    }


def _extract_clean_lyric_excerpt(plain_lyrics: str, max_chars: int = 800) -> str:
    if not plain_lyrics:
        return ""
    lines = []
    total_len = 0
    for raw in str(plain_lyrics).splitlines():
        line = raw.strip()
        if not line or _STRUCTURAL_LYRIC_HEADER_RE.match(line):
            continue
        lines.append(line)
        total_len += len(line) + 1
        if total_len >= max_chars:
            break
    joined = " / ".join(lines)
    return joined[:max_chars].strip()


def _build_metadata_prefix_parts(
    themes: Sequence[str] = (),
    mood: str = "",
    subthemes: Optional[Sequence[str]] = None,
    artist: str = "",
    title: str = "",
    genre: str = "",
) -> List[str]:
    parts: List[str] = []
    if artist or title:
        parts.append(f"{artist} - {title}".strip(" -"))
    if genre:
        parts.append(f"Género: {genre}")
    clean_themes = [str(t).strip() for t in (themes or []) if str(t).strip()]
    clean_subs = [str(s).strip() for s in (subthemes or []) if str(s).strip()]
    if clean_themes:
        parts.append(f"Tema: {', '.join(clean_themes[:4])}")
    if clean_subs:
        parts.append(f"Subtemas: {', '.join(clean_subs[:6])}")
    if mood:
        parts.append(f"Tono emocional: {str(mood).strip()}")
    return parts


def build_lyric_passage_text(
    summary: str,
    themes: Sequence[str],
    mood: str,
    plain_lyrics: str = "",
    subthemes: Optional[Sequence[str]] = None,
    artist: str = "",
    title: str = "",
    genre: str = "",
) -> str:
    """Construye el texto semántico compacto para indexación neural E5 (passage: ...)."""
    parts = _build_metadata_prefix_parts(
        themes=themes,
        mood=mood,
        subthemes=subthemes,
        artist=artist,
        title=title,
        genre=genre,
    )
    if summary:
        parts.append(f"Resumen: {str(summary).strip()[:500]}")
    excerpt = _extract_clean_lyric_excerpt(plain_lyrics, max_chars=750)
    if excerpt:
        parts.append(f"Letra: {excerpt}")
    combined = " | ".join(p for p in parts if p)
    return combined[:1500] if combined else "canción sin descripción lírica"


def split_lyrics_into_stanza_chunks(
    plain_lyrics: str,
    max_chunks: int = MAX_LYRIC_STANZA_CHUNKS,
    target_chars: int = 420,
    max_chars: int = 560,
) -> List[str]:
    """Segmenta una letra completa en bloques/estrofas representativas cubriendo principio, desarrollo y final."""
    if not plain_lyrics or not str(plain_lyrics).strip():
        return []

    raw_stanzas: List[List[str]] = []
    cur: List[str] = []
    for raw in str(plain_lyrics).splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line or _STRUCTURAL_LYRIC_HEADER_RE.match(line):
            if cur:
                raw_stanzas.append(cur)
                cur = []
            continue
        cur.append(line)
    if cur:
        raw_stanzas.append(cur)

    if not raw_stanzas:
        return []

    # Subdividir estrofas muy largas (p. ej. letras sin saltos de párrafo) con solapamiento de 1 verso
    sized_blocks: List[str] = []
    for st_lines in raw_stanzas:
        joined = " / ".join(st_lines)
        if len(joined) <= max_chars:
            sized_blocks.append(joined)
            continue

        win: List[str] = []
        win_len = 0
        for line in st_lines:
            clean_ln = line[:max_chars]
            added_len = len(clean_ln) + (3 if win else 0)
            if win and (win_len + added_len) > target_chars:
                sized_blocks.append(" / ".join(win)[:max_chars].strip())
                overlap = win[-1] if len(win) >= 2 and (len(win[-1]) + 3 + len(clean_ln)) <= max_chars else None
                win = [overlap] if overlap else []
                win_len = len(overlap) if overlap else 0
            win.append(clean_ln)
            win_len += len(clean_ln) + (3 if len(win) > 1 else 0)
        if win:
            sized_blocks.append(" / ".join(win)[:max_chars].strip())

    # Fusionar bloques demasiado breves (<120 chars) con adyacentes si caben en max_chars
    merged: List[str] = []
    for blk in sized_blocks:
        if not blk:
            continue
        if merged and (len(merged[-1]) < 120 or len(blk) < 100) and (len(merged[-1]) + 3 + len(blk)) <= max_chars:
            merged[-1] = f"{merged[-1]} / {blk}"
        else:
            merged.append(blk)

    # Deduplicar estribillos o estrofas repetidas preservando el orden cronológico
    deduped: List[str] = []
    seen_norms: set[str] = set()
    for blk in merged:
        norm = _strip_accents_lower(blk)
        if not norm or norm in seen_norms:
            continue
        seen_norms.add(norm)
        deduped.append(blk)

    if len(deduped) <= max_chunks:
        return deduped

    # Muestreo uniforme de principio a fin para preservar cobertura completa sin exceder max_chunks
    sel_idxs: List[int] = []
    for idx_f in np.linspace(0, len(deduped) - 1, max_chunks):
        idx_i = int(round(float(idx_f)))
        if idx_i not in sel_idxs:
            sel_idxs.append(idx_i)
    return [deduped[i] for i in sel_idxs]


def build_lyric_stanza_passage_text(
    stanza_text: str,
    themes: Sequence[str] = (),
    mood: str = "",
    subthemes: Optional[Sequence[str]] = None,
    artist: str = "",
    title: str = "",
    genre: str = "",
) -> str:
    """Construye un pasaje E5 contextualizado para una estrofa concreta."""
    parts = _build_metadata_prefix_parts(
        themes=themes,
        mood=mood,
        subthemes=subthemes,
        artist=artist,
        title=title,
        genre=genre,
    )
    clean_stanza = str(stanza_text or "").strip()
    if clean_stanza:
        parts.append(f"Estrofa: {clean_stanza}")
    combined = " | ".join(p for p in parts if p)
    return combined[:1200] if combined else "canción sin descripción lírica"


def _encode_e5_raw(prefixed_texts: List[str], batch_size: int = 128, max_length: int = 384) -> np.ndarray:
    if not prefixed_texts:
        return np.zeros((0, E5_EMBEDDING_DIM), dtype=np.float32)

    status = ensure_e5_loaded()
    if not status["loaded"]:
        raise RuntimeError(f"No se pudo cargar {E5_MODEL_ID}: {status.get('error')}")

    import torch
    import torch.nn.functional as F

    tokenizer = _E5_STATE["tokenizer"]
    model = _E5_STATE["model"]
    device = _E5_STATE["device"]
    use_fp16 = bool(_E5_STATE["fp16"])

    outputs_np: List[np.ndarray] = []
    bs = max(1, int(batch_size))
    with _E5_LOCK:
        with torch.inference_mode():
            for start in range(0, len(prefixed_texts), bs):
                chunk = prefixed_texts[start : start + bs]
                encoded = tokenizer(
                    chunk,
                    max_length=max_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                encoded_dev = {k: v.to(device, non_blocking=True) for k, v in encoded.items()}
                if use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        model_out = model(**encoded_dev)
                else:
                    model_out = model(**encoded_dev)
                last_hidden = model_out.last_hidden_state.float()
                mask = encoded_dev["attention_mask"].unsqueeze(-1).expand(last_hidden.size()).float()
                pooled = (last_hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
                normed = F.normalize(pooled, p=2, dim=-1)
                outputs_np.append(normed.detach().cpu().numpy().astype(np.float32, copy=False))

    return np.ascontiguousarray(np.vstack(outputs_np), dtype=np.float32)


def encode_e5_passages(texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
    """Codifica textos de pistas/documentos como embeddings E5 768D normalizados L2."""
    if not texts:
        return np.zeros((0, E5_EMBEDDING_DIM), dtype=np.float32)
    prefixed = [
        f"passage: {str(t).strip()}" if str(t or "").strip() else "passage: canción sin descripción"
        for t in texts
    ]
    return _encode_e5_raw(prefixed, batch_size=batch_size, max_length=384)


def encode_e5_query(query: str) -> np.ndarray:
    """Codifica una consulta natural como embedding E5 768D normalizado L2 (con caché LRU)."""
    clean_q = str(query or "").strip()
    if not clean_q:
        return np.zeros(E5_EMBEDDING_DIM, dtype=np.float32)

    with _QUERY_E5_CACHE_LOCK:
        cached = _QUERY_E5_CACHE.get(clean_q)
        if cached is not None:
            _QUERY_E5_CACHE.move_to_end(clean_q)
            return cached.copy()

    vec = _encode_e5_raw([f"query: {clean_q}"], batch_size=1, max_length=256)[0]
    with _QUERY_E5_CACHE_LOCK:
        _QUERY_E5_CACHE[clean_q] = vec.copy()
        while len(_QUERY_E5_CACHE) > _QUERY_E5_CACHE_MAX:
            _QUERY_E5_CACHE.popitem(last=False)
    return vec


def rerank_candidates(
    query: str,
    candidate_texts: Sequence[str],
    batch_size: int = 32,
) -> np.ndarray:
    """Puntúa pares (query, candidate_text) con BAAI/bge-reranker-v2-m3 y devuelve scores [0, 1]."""
    if not candidate_texts:
        return np.zeros((0,), dtype=np.float32)
    clean_q = str(query or "").strip()
    if not clean_q:
        return np.zeros((len(candidate_texts),), dtype=np.float32)

    status = ensure_reranker_loaded()
    if not status["loaded"]:
        logger.warning("Reranker unavailable (%s); returning neutral scores", status.get("error"))
        return np.full((len(candidate_texts),), 0.5, dtype=np.float32)

    import torch

    tokenizer = _RERANKER_STATE["tokenizer"]
    model = _RERANKER_STATE["model"]
    device = _RERANKER_STATE["device"]
    use_fp16 = bool(_RERANKER_STATE["fp16"])

    pairs = [(clean_q, str(txt or "").strip()[:1600] or "track") for txt in candidate_texts]
    all_scores: List[np.ndarray] = []
    bs = max(1, int(batch_size))

    with _RERANKER_LOCK:
        with torch.inference_mode():
            for start in range(0, len(pairs), bs):
                chunk = pairs[start : start + bs]
                encoded = tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                encoded_dev = {k: v.to(device, non_blocking=True) for k, v in encoded.items()}
                if use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = model(**encoded_dev).logits.view(-1)
                else:
                    logits = model(**encoded_dev).logits.view(-1)
                probs = torch.sigmoid(logits.float())
                all_scores.append(probs.detach().cpu().numpy().astype(np.float32, copy=False))

    return np.ascontiguousarray(np.concatenate(all_scores), dtype=np.float32)


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = np.where(norms > 1e-8, norms, 1.0)
    out = mat / safe
    out[norms.ravel() <= 1e-8] = 0.0
    return np.ascontiguousarray(out, dtype=np.float32)


def _l2_normalize_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32, copy=False)


def _build_dsp_feature_arrays(items: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    n = len(items)
    bpm = np.zeros(n, dtype=np.float32)
    energy = np.zeros(n, dtype=np.float32)
    centroid = np.zeros(n, dtype=np.float32)
    harmonic = np.full(n, -1.0, dtype=np.float32)
    percussive = np.full(n, -1.0, dtype=np.float32)
    beat_stab = np.full(n, -1.0, dtype=np.float32)
    onset_dens = np.full(n, -1.0, dtype=np.float32)
    dyn_range = np.full(n, -1.0, dtype=np.float32)
    vocal = np.full(n, -1.0, dtype=np.float32)
    flatness = np.full(n, -1.0, dtype=np.float32)
    is_inst = np.zeros(n, dtype=bool)
    is_live = np.zeros(n, dtype=bool)

    for i, it in enumerate(items):
        bpm[i] = float(it.get("bpm") or 0.0)
        energy[i] = float(it.get("rms_energy_mean") or 0.0)
        centroid[i] = float(it.get("spectral_centroid_mean") or 0.0)
        if it.get("harmonic_ratio") is not None:
            harmonic[i] = float(it["harmonic_ratio"])
        if it.get("percussive_ratio") is not None:
            percussive[i] = float(it["percussive_ratio"])
        if it.get("beat_stability") is not None:
            beat_stab[i] = float(it["beat_stability"])
        if it.get("onset_density_per_sec") is not None:
            onset_dens[i] = float(it["onset_density_per_sec"])
        if it.get("dynamic_range_db") is not None:
            dyn_range[i] = float(it["dynamic_range_db"])
        if it.get("vocal_score") is not None:
            vocal[i] = float(it["vocal_score"])
        if it.get("spectral_flatness_mean") is not None:
            flatness[i] = float(it["spectral_flatness_mean"])
        is_inst[i] = bool(it.get("is_instrumental"))
        is_live[i] = bool(it.get("is_live"))

    return {
        "bpm": bpm,
        "energy": energy,
        "centroid": centroid,
        "harmonic_ratio": harmonic,
        "percussive_ratio": percussive,
        "beat_stability": beat_stab,
        "onset_density": onset_dens,
        "dynamic_range": dyn_range,
        "vocal_score": vocal,
        "flatness": flatness,
        "is_instrumental": is_inst,
        "is_live": is_live,
    }


def build_centered_clap_matrix_and_prototypes(
    items: List[Dict[str, Any]],
    e5_emb_matrix: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Construye la matriz CLAP 512D centrada en la media global y normalizada L2,
    junto con prototipos acústicos (géneros, tags, moods y arquetipos DSP) proyectados
    en paralelo a E5 (768D) y CLAP centrado (512D).
    """
    n = len(items)
    dsp_arrays = _build_dsp_feature_arrays(items)

    raw_clap = np.zeros((n, CLAP_EMBEDDING_DIM), dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)
    for i, it in enumerate(items):
        cv = it.get("clap_embedding")
        if cv is not None:
            arr = np.asarray(cv, dtype=np.float32)
            if arr.shape == (CLAP_EMBEDDING_DIM,) and np.all(np.isfinite(arr)):
                nrm = float(np.linalg.norm(arr))
                if nrm > 1e-6:
                    raw_clap[i] = arr / nrm
                    valid_mask[i] = True

    n_valid = int(np.sum(valid_mask))
    global_mean = np.zeros(CLAP_EMBEDDING_DIM, dtype=np.float32)
    centered_clap = np.zeros((n, CLAP_EMBEDDING_DIM), dtype=np.float32)

    if n_valid > 0:
        valid_vecs = raw_clap[valid_mask]
        if n_valid >= 8:
            # Solo centramos cuando existe un fondo estadístico real (elimina el colapso isotrópico ~0.956 de larger_clap_music)
            global_mean = np.mean(valid_vecs, axis=0).astype(np.float32)
            valid_centered = _l2_normalize_rows(valid_vecs - global_mean)
        else:
            valid_centered = _l2_normalize_rows(valid_vecs)
        centered_clap[valid_mask] = valid_centered

    # Preparar índices textuales compactos de tags/géneros por ítem para matching rápido
    item_tag_norms: List[set[str]] = []
    genre_groups: Dict[str, List[int]] = defaultdict(list)
    tag_groups: Dict[str, List[int]] = defaultdict(list)
    mood_groups: Dict[str, List[int]] = defaultdict(list)

    for i, it in enumerate(items):
        tags_norm_set: set[str] = set()
        mg_id = int(it.get("macro_genre_id") or 0)
        mg_raw = str(it.get("macro_genre") or "").strip()
        if mg_id > 0 and mg_raw:
            mg_norm = _strip_accents_lower(mg_raw)
            if mg_norm:
                tags_norm_set.add(mg_norm)
                if valid_mask[i]:
                    genre_groups[mg_raw].append(i)
        for sub in (it.get("clean_subgenres") or []):
            sub_s = str(sub or "").strip()
            sub_n = _strip_accents_lower(sub_s)
            if len(sub_n) >= 2:
                tags_norm_set.add(sub_n)
                if valid_mask[i]:
                    genre_groups[sub_s].append(i)
        g_raw = str(it.get("genre") or "").strip()
        g_norm = _strip_accents_lower(g_raw)
        if g_norm and g_norm not in ("unknown", "desconocido", "varios", "various"):
            tags_norm_set.add(g_norm)
            if valid_mask[i] and mg_id <= 0:
                genre_groups[g_raw].append(i)
        for tg in (it.get("external_tags") or []):
            t_s = str(tg or "").strip()
            t_n = _strip_accents_lower(t_s)
            if len(t_n) >= 2:
                tags_norm_set.add(t_n)
                if valid_mask[i]:
                    tag_groups[t_s].append(i)
        md_raw = str(it.get("emotional_tone") or "").strip()
        md_norm = _strip_accents_lower(md_raw)
        if md_norm:
            tags_norm_set.add(md_norm)
            if valid_mask[i]:
                mood_groups[md_raw].append(i)
        item_tag_norms.append(tags_norm_set)

    proto_texts: List[str] = []
    proto_labels: List[str] = []
    proto_clap_vecs: List[np.ndarray] = []

    if n_valid > 0:
        min_group = 4 if n >= 200 else 1

        def _add_prototype(label: str, desc_text: str, idxs: List[int]) -> None:
            if len(idxs) < min_group:
                return
            centroid = _l2_normalize_vec(np.mean(centered_clap[idxs], axis=0))
            if float(np.linalg.norm(centroid)) > 1e-6:
                proto_labels.append(label)
                proto_texts.append(desc_text)
                proto_clap_vecs.append(centroid)

        for g_label, idxs in sorted(genre_groups.items(), key=lambda kv: -len(kv[1]))[:60]:
            avg_bpm = float(np.mean(dsp_arrays["bpm"][idxs])) if np.any(dsp_arrays["bpm"][idxs] > 0) else 0.0
            _add_prototype(
                f"genre:{g_label}",
                f"estilo musical género {g_label} music genre sound {avg_bpm:.0f} bpm",
                idxs,
            )

        for t_label, idxs in sorted(tag_groups.items(), key=lambda kv: -len(kv[1]))[:90]:
            _add_prototype(
                f"tag:{t_label}",
                f"sonido textura estilo musical {t_label} acoustic style tag",
                idxs,
            )

        for m_label, idxs in sorted(mood_groups.items(), key=lambda kv: -len(kv[1]))[:35]:
            _add_prototype(
                f"mood:{m_label}",
                f"atmósfera musical estado emocional {m_label} soundscape vibe",
                idxs,
            )

        # Arquetipos acústicos DSP puros para anclar descripciones sonoras sin depender de tags
        valid_indices = np.where(valid_mask)[0]
        if valid_indices.size > 0:
            en = dsp_arrays["energy"]
            bp = dsp_arrays["bpm"]
            ce = dsp_arrays["centroid"]
            hr = dsp_arrays["harmonic_ratio"]
            pr = dsp_arrays["percussive_ratio"]
            bs = dsp_arrays["beat_stability"]
            od = dsp_arrays["onset_density"]
            dr = dsp_arrays["dynamic_range"]
            vo = dsp_arrays["vocal_score"]
            inst = dsp_arrays["is_instrumental"]

            pos_en = en[valid_mask & (en > 0)]
            en_hi = float(np.percentile(pos_en, 75)) if pos_en.size >= 4 else 0.22
            en_lo = float(np.percentile(pos_en, 25)) if pos_en.size >= 4 else 0.10

            archetype_specs: List[Tuple[str, str, np.ndarray]] = [
                (
                    "dsp:instrumental",
                    "música puramente instrumental sin voz solo instrumentos orchestral solo piano guitar beat instrumental without vocals",
                    valid_mask & (inst | ((vo >= 0.0) & (vo < 0.28))),
                ),
                (
                    "dsp:vocal_prominent",
                    "voz protagonista canto expresivo melodía vocal prominente singing vocals prominent voice",
                    valid_mask & (~inst) & (vo >= 0.62),
                ),
                (
                    "dsp:heavy_energetic",
                    "sonido pesado agresivo enérgico potente distorsionado intenso percusivo heavy loud intense aggressive distorted",
                    valid_mask & (en >= en_hi) & ((od >= 3.2) | (od < 0)),
                ),
                (
                    "dsp:soft_calm_acoustic",
                    "sonido suave tranquilo íntimo relajante acústico cálido delicado baja energía soft calm gentle quiet peaceful intimate",
                    valid_mask & (en > 0) & (en <= en_lo) & ((hr >= 0.65) | (hr < 0)),
                ),
                (
                    "dsp:harmonic_organic",
                    "instrumentación acústica cálida armónica guitarra piano cuerdas orgánico acoustic organic harmonic warm strings guitar piano",
                    valid_mask & (hr >= 0.72) & ((ce <= 2500) | (ce <= 0)),
                ),
                (
                    "dsp:electronic_percussive_dance",
                    "electrónica sintetizador ritmo percusivo bailable beat estable club synth electronic danceable beat drums",
                    valid_mask & (bs >= 0.85) & ((pr >= 0.25) | (bp >= 112)),
                ),
                (
                    "dsp:fast_upbeat",
                    "tempo rápido acelerado frenético animado high bpm fast pace rapid energetic",
                    valid_mask & (bp >= 132.0),
                ),
                (
                    "dsp:slow_downtempo",
                    "tempo lento pausado hipnótico atmosférico slow tempo downtempo brooding ambient",
                    valid_mask & (bp > 0.0) & (bp <= 86.0),
                ),
                (
                    "dsp:dark_deep_bass",
                    "sonido oscuro profundo graves potentes atmósfera nocturna densa dark deep bass nocturnal warm low frequency",
                    valid_mask & (ce > 0.0) & (ce <= 1850.0),
                ),
                (
                    "dsp:bright_airy",
                    "sonido brillante cristalino agudo luminoso claro atmosférico bright crisp shimmering airy treble",
                    valid_mask & (ce >= 2900.0),
                ),
                (
                    "dsp:dynamic_epic",
                    "dinámica amplia crescendo épico cinematográfico dramático contrastado dynamic range orchestral crescendo epic builds",
                    valid_mask & (dr >= 15.0),
                ),
            ]
            for a_label, a_desc, a_mask in archetype_specs:
                a_idxs = np.where(a_mask)[0].tolist()
                if a_idxs:
                    centroid = _l2_normalize_vec(np.mean(centered_clap[a_idxs], axis=0))
                    if float(np.linalg.norm(centroid)) > 1e-6:
                        proto_labels.append(a_label)
                        proto_texts.append(a_desc)
                        proto_clap_vecs.append(centroid)

    if proto_texts:
        proto_e5 = encode_e5_passages(proto_texts, batch_size=128)
        proto_clap = np.ascontiguousarray(np.vstack(proto_clap_vecs), dtype=np.float32)
    else:
        proto_e5 = np.zeros((0, E5_EMBEDDING_DIM), dtype=np.float32)
        proto_clap = np.zeros((0, CLAP_EMBEDDING_DIM), dtype=np.float32)

    return {
        "clap_matrix": centered_clap,
        "clap_valid_mask": valid_mask,
        "clap_global_mean": global_mean,
        "dsp_arrays": dsp_arrays,
        "item_tag_norms": item_tag_norms,
        "prototype_labels": proto_labels,
        "prototype_e5_matrix": proto_e5,
        "prototype_clap_matrix": proto_clap,
    }


def _score_dsp_descriptors_for_query(
    q_norm: str,
    dsp: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, List[str]]:
    """Traduce descriptores sonoros bilingües a afinidades físicas continuas [0, 1] sobre el catálogo."""
    n = len(dsp["bpm"])
    if n == 0:
        return np.zeros(0, dtype=np.float32), []

    components: List[np.ndarray] = []
    matched_cues: List[str] = []

    def _has_any(patterns: Tuple[str, ...]) -> bool:
        return any(re.search(rf"\b{p}\w*", q_norm) for p in patterns)

    bp = dsp["bpm"]
    en = dsp["energy"]
    ce = dsp["centroid"]
    hr = dsp["harmonic_ratio"]
    pr = dsp["percussive_ratio"]
    od = dsp["onset_density"]
    dr = dsp["dynamic_range"]
    vo = dsp["vocal_score"]
    inst = dsp["is_instrumental"]

    # Energía / Intensidad
    if _has_any(("pesad", "heavy", "agresiv", "aggressive", "intens", "potente", "fuerte", "loud", "brutal", "explosiv", "distors", "distortion", "energetic", "energ")):
        en_norm = np.clip((en - 0.08) / 0.22, 0.0, 1.0)
        od_part = np.where(od >= 0, np.clip((od - 2.0) / 3.5, 0.0, 1.0), en_norm)
        components.append((0.65 * en_norm + 0.35 * od_part).astype(np.float32))
        matched_cues.append("alta energía/intensidad")
    elif _has_any(("suave", "soft", "tranquil", "calm", "quiet", "delicad", "intimo", "intima", "intimate", "relaj", "peaceful", "gentle", "chill", "minimal")):
        en_norm = np.where(en > 0, np.clip(1.0 - (en - 0.03) / 0.20, 0.0, 1.0), 0.3)
        od_part = np.where(od >= 0, np.clip(1.0 - (od - 1.0) / 3.5, 0.0, 1.0), en_norm)
        components.append((0.65 * en_norm + 0.35 * od_part).astype(np.float32))
        matched_cues.append("baja energía/suave")

    # Tempo / BPM
    if _has_any(("rapid", "fast", "acelerad", "upbeat", "frenetic", "speed", "veloc")):
        bp_s = np.where(bp > 0, np.clip((bp - 95.0) / 65.0, 0.0, 1.0), 0.2)
        components.append(bp_s.astype(np.float32))
        matched_cues.append("tempo rápido")
    elif _has_any(("lent", "slow", "pausad", "downtempo", "balada", "ballad", "hipnotic", "hypnotic")):
        bp_s = np.where(bp > 0, np.clip(1.0 - (bp - 65.0) / 55.0, 0.0, 1.0), 0.2)
        components.append(bp_s.astype(np.float32))
        matched_cues.append("tempo lento")

    # Brillo / Oscuridad espectral
    if _has_any(("oscur", "dark", "grave", "bass", "bajos", "sub", "nocturn", "deep", "profund", "calid", "warm")):
        ce_s = np.where(ce > 0, np.clip(1.0 - (ce - 1100.0) / 2200.0, 0.0, 1.0), 0.3)
        components.append(ce_s.astype(np.float32))
        matched_cues.append("timbre oscuro/cálido")
    elif _has_any(("brillant", "bright", "agud", "luminos", "cristalin", "crisp", "airy", "shimmer")):
        ce_s = np.where(ce > 0, np.clip((ce - 1600.0) / 2200.0, 0.0, 1.0), 0.3)
        components.append(ce_s.astype(np.float32))
        matched_cues.append("timbre brillante")

    # Armónico / Acústico vs Percusivo / Rítmico / Electrónico
    if _has_any(("acustic", "acoustic", "armonic", "harmonic", "guitar", "piano", "cuerda", "string", "violin", "cello", "folclor", "folk", "unplugged", "ambient", "atmosfer", "atmospheric")):
        hr_s = np.where(hr >= 0, np.clip((hr - 0.40) / 0.50, 0.0, 1.0), 0.5)
        components.append(hr_s.astype(np.float32))
        matched_cues.append("carácter armónico/orgánico")
    if _has_any(("percusiv", "percuss", "bateria", "drum", "ritmic", "rhythm", "groove", "bail", "dance", "electronic", "synth", "sintetiz", "beat", "techno", "house", "hip hop", "rap", "trap")):
        pr_s = np.where(pr >= 0, np.clip(pr / 0.45, 0.0, 1.0), 0.4)
        bs = dsp["beat_stability"]
        bs_s = np.where(bs >= 0, np.clip(bs, 0.0, 1.0), 0.4)
        components.append((0.60 * pr_s + 0.40 * bs_s).astype(np.float32))
        matched_cues.append("percusivo/rítmico")

    # Instrumental vs Vocal
    if _has_any(("instrumental", "sin voz", "without vocals", "no vocals", "no singing", "solo musica")):
        v_s = np.where(inst, 1.0, np.where(vo >= 0, np.clip(1.0 - vo / 0.55, 0.0, 1.0), 0.1))
        components.append(v_s.astype(np.float32))
        matched_cues.append("instrumental")
    elif _has_any(("voz", "vocal", "cant", "singing", "choir", "coro", "a capella", "acapella")):
        v_s = np.where(inst, 0.0, np.where(vo >= 0, np.clip(vo, 0.0, 1.0), 0.5))
        components.append(v_s.astype(np.float32))
        matched_cues.append("presencia vocal")

    # Dinámica / Épico / Cinematográfico
    if _has_any(("dinamic", "dynamic", "epic", "crescendo", "orquest", "orchestr", "cinem", "dramatic", "progresiv", "progressive")):
        dr_s = np.where(dr >= 0, np.clip((dr - 8.0) / 14.0, 0.0, 1.0), 0.35)
        components.append(dr_s.astype(np.float32))
        matched_cues.append("rango dinámico/épico")

    if not components:
        return np.zeros(n, dtype=np.float32), []

    stacked = np.mean(np.vstack(components), axis=0).astype(np.float32)
    return np.clip(stacked, 0.0, 1.0), matched_cues


def score_acoustic_query(
    acoustic_query: str,
    rag_bundle: Dict[str, Any],
    query_e5_vec: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Proyecta una descripción sonora/acústica en lenguaje natural (ES/EN) sobre el catálogo usando:
    1) Prototipos CLAP 512D centrados anclados en audio + pseudo-relevancia (PRF) de ejemplares.
    2) Afinidad física continua sobre descriptores DSP (BPM, energía, centroid, H/P, vocal, DR).
    3) Coincidencia de géneros, etiquetas externas (Last.fm / audio_llm) y moods.
    """
    corpus: List[Dict[str, Any]] = rag_bundle.get("corpus") or []
    n = len(corpus)
    if n == 0:
        return np.zeros(0, dtype=np.float32), {"matched_cues": [], "matched_prototypes": [], "used_clap": False}

    clean_q = str(acoustic_query or "").strip()
    if not clean_q:
        return np.zeros(n, dtype=np.float32), {"matched_cues": [], "matched_prototypes": [], "used_clap": False}

    q_norm = _strip_accents_lower(clean_q)
    q_tokens = [t for t in re.findall(r"[a-z0-9]{2,}", q_norm) if t not in {"con", "sin", "muy", "poco", "como", "para", "that", "with", "and", "the", "music", "musica", "sonido", "sound"}]

    if query_e5_vec is None:
        query_e5_vec = encode_e5_query(clean_q)

    # 1. Afinidad con tags / géneros / audio_llm_summary
    tag_scores = np.zeros(n, dtype=np.float32)
    item_tag_norms: List[set[str]] = rag_bundle.get("item_tag_norms") or [set() for _ in range(n)]
    if q_tokens:
        for i in range(n):
            t_set = item_tag_norms[i]
            hits = 0.0
            for tok in q_tokens:
                if tok in t_set:
                    hits += 1.0
                elif any(tok in tg for tg in t_set):
                    hits += 0.65
            audio_sum = str(corpus[i].get("audio_llm_summary") or "").lower()
            if audio_sum:
                for tok in q_tokens:
                    if tok in audio_sum:
                        hits += 0.5
            if hits > 0:
                tag_scores[i] = float(min(1.0, hits / max(1.0, min(len(q_tokens), 3))))

    # 2. Descriptores físicos DSP
    dsp_arrays = rag_bundle.get("dsp_arrays")
    if dsp_arrays is None:
        dsp_arrays = _build_dsp_feature_arrays(corpus)
    dsp_scores, matched_cues = _score_dsp_descriptors_for_query(q_norm, dsp_arrays)

    # 3. Similitud E5 auxiliar contra descripciones existentes (mood/resumen)
    emb_matrix = rag_bundle.get("emb_matrix")
    if emb_matrix is not None and emb_matrix.shape[0] == n and float(np.linalg.norm(query_e5_vec)) > 1e-6:
        raw_e5 = np.clip(emb_matrix @ query_e5_vec, 0.0, 1.0).astype(np.float32)
    else:
        raw_e5 = np.zeros(n, dtype=np.float32)

    # 4. Proyección en espacio CLAP 512D centrado
    clap_matrix = rag_bundle.get("clap_matrix")
    clap_valid_mask = rag_bundle.get("clap_valid_mask")
    proto_e5 = rag_bundle.get("prototype_e5_matrix")
    proto_clap = rag_bundle.get("prototype_clap_matrix")
    proto_labels: List[str] = rag_bundle.get("prototype_labels") or []

    used_clap = False
    matched_prototypes: List[str] = []
    clap_scores = np.zeros(n, dtype=np.float32)

    if (
        clap_matrix is not None
        and clap_valid_mask is not None
        and clap_matrix.shape[0] == n
        and bool(np.any(clap_valid_mask))
    ):
        proto_vec = np.zeros(CLAP_EMBEDDING_DIM, dtype=np.float32)
        if proto_e5 is not None and proto_e5.shape[0] > 0 and float(np.linalg.norm(query_e5_vec)) > 1e-6:
            p_sims = proto_e5 @ query_e5_vec
            top_k_p = min(8, len(p_sims))
            top_p_idx = np.argsort(p_sims)[::-1][:top_k_p]
            weights = np.maximum(p_sims[top_p_idx], 0.0)
            # Enfatizar los prototipos claramente por encima del nivel mínimo
            w_min = float(np.min(weights))
            rel_w = np.power(np.maximum(weights - w_min + 0.02, 0.01), 2.0)
            rel_w /= np.sum(rel_w)
            proto_vec = _l2_normalize_vec(np.sum(proto_clap[top_p_idx] * rel_w[:, None], axis=0))
            matched_prototypes = [proto_labels[int(idx)] for idx in top_p_idx[:4]]

        # Pseudo-relevancia (PRF): anclas concretas del catálogo que cumplen tags + DSP + E5
        pre_anchor = (0.42 * tag_scores + 0.38 * dsp_scores + 0.20 * raw_e5).astype(np.float32)
        pre_anchor[~clap_valid_mask] = -1.0
        n_prf = min(24, int(np.sum(clap_valid_mask)))
        prf_vec = np.zeros(CLAP_EMBEDDING_DIM, dtype=np.float32)
        if n_prf > 0 and float(np.max(pre_anchor)) > 0.08:
            prf_idx = np.argsort(pre_anchor)[::-1][:n_prf]
            prf_w = np.maximum(pre_anchor[prf_idx], 0.01)
            prf_w = prf_w / np.sum(prf_w)
            prf_vec = _l2_normalize_vec(np.sum(clap_matrix[prf_idx] * prf_w[:, None], axis=0))

        has_proto = float(np.linalg.norm(proto_vec)) > 1e-6
        has_prf = float(np.linalg.norm(prf_vec)) > 1e-6
        if has_proto and has_prf:
            target_clap = _l2_normalize_vec(0.55 * proto_vec + 0.45 * prf_vec)
        elif has_proto:
            target_clap = proto_vec
        else:
            target_clap = prf_vec

        if float(np.linalg.norm(target_clap)) > 1e-6:
            used_clap = True
            raw_cos = clap_matrix @ target_clap
            clap_scores = np.where(
                clap_valid_mask,
                np.clip((raw_cos + 0.15) / 1.15, 0.0, 1.0),
                0.0,
            ).astype(np.float32)

    has_dsp = bool(matched_cues)
    has_tags = float(np.max(tag_scores)) > 0.0 if n > 0 else False

    if used_clap:
        if has_dsp and has_tags:
            combined = 0.48 * clap_scores + 0.30 * dsp_scores + 0.22 * tag_scores
        elif has_dsp:
            combined = 0.56 * clap_scores + 0.44 * dsp_scores
        elif has_tags:
            combined = 0.58 * clap_scores + 0.42 * tag_scores
        else:
            combined = 0.80 * clap_scores + 0.20 * raw_e5
        if not bool(np.all(clap_valid_mask)):
            fallback = (0.55 * dsp_scores + 0.30 * tag_scores + 0.15 * raw_e5).astype(np.float32)
            combined = np.where(clap_valid_mask, combined, fallback)
    else:
        combined = 0.50 * dsp_scores + 0.30 * tag_scores + 0.20 * raw_e5

    return np.clip(combined, 0.0, 1.0).astype(np.float32), {
        "matched_cues": matched_cues,
        "matched_prototypes": matched_prototypes,
        "used_clap": used_clap,
    }
