"""Servicio de Saneamiento Inteligente y Taxonomía Jerárquica de Géneros (2 niveles) vía LM Studio."""

from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

from config import DB_PATH
from database import (
    CANONICAL_MACRO_GENRES,
    MACRO_GENRE_BY_ID,
    MACRO_GENRE_BY_NORM_NAME,
    fetch_albums_for_genre_taxonomy,
    get_genre_taxonomy_summary,
    save_album_genre_taxonomy_atomic,
)
from services.chatbot_agent import get_local_llm_auth_headers
from services.lmstudio_client import (
    call_lmstudio_chat,
    extract_json_dict,
    get_llm_max_concurrency,
    resolve_lmstudio_runtime,
    wait_if_interactive_llm_busy,
)

logger = logging.getLogger("sonic_anima.genre_taxonomy")

_GENERIC_SUBGENRES = {
    "",
    "music",
    "música",
    "musica",
    "unknown",
    "other",
    "otro",
    "otros",
    "general",
    "misc",
    "various",
    "varios",
    "none",
    "null",
    "n/a",
    "seen live",
    "favorites",
    "favorite",
    "albums i own",
}

_GENRE_TAXONOMY_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "macro_genre_id": {"type": "integer"},
        "macro_genre": {"type": "string"},
        "clean_subgenres": {
            "type": "array",
            "items": {"type": "string"},
        },
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": [
        "macro_genre_id",
        "macro_genre",
        "clean_subgenres",
        "confidence",
        "rationale",
    ],
    "additionalProperties": False,
}


def _macro_genres_prompt_block() -> str:
    return "\n".join(
        f"{int(g['id'])}. {g['name']} — {g['description']}"
        for g in CANONICAL_MACRO_GENRES
    )


def _clean_subgenre_label(raw: str) -> str:
    txt = re.sub(r"[\[\]{}\"'#]+", "", str(raw or "")).strip()
    txt = re.sub(r"\s+", " ", txt)
    if not txt or txt.lower() in _GENERIC_SUBGENRES:
        return ""
    if len(txt) > 36:
        txt = txt[:36].strip()
    # Preservar acrónimos conocidos o capitalización limpia
    words = []
    for w in txt.split(" "):
        low = w.lower()
        if low in ("edm", "idm", "ebm", "ost", "vgm", "aor", "nwobhm", "j-pop", "j-rock", "k-pop", "r&b"):
            words.append(w.upper() if low not in ("j-pop", "j-rock", "k-pop") else w[:2].upper() + w[2:].capitalize())
        elif low in ("and", "of", "the", "&", "y", "de"):
            words.append(low)
        elif w.isupper() and len(w) <= 4:
            words.append(w)
        else:
            words.append(w[:1].upper() + w[1:])
    return " ".join(words)


def _normalize_taxonomy_payload(
    parsed: Optional[Dict[str, Any]],
    fallback_raw_genres: Sequence[str],
) -> Tuple[int, str, List[str], float, str]:
    """Valida y normaliza la respuesta del LLM contra los 16 Macro-Géneros canónicos."""
    macro_id = 0
    if isinstance(parsed, dict):
        try:
            cand_id = int(parsed.get("macro_genre_id") or 0)
            if cand_id in MACRO_GENRE_BY_ID:
                macro_id = cand_id
        except Exception:
            pass

        if macro_id == 0:
            raw_name = str(parsed.get("macro_genre") or "").strip().lower()
            if raw_name in MACRO_GENRE_BY_NORM_NAME:
                macro_id = int(MACRO_GENRE_BY_NORM_NAME[raw_name]["id"])
            elif raw_name:
                for name_norm, entry in MACRO_GENRE_BY_NORM_NAME.items():
                    if raw_name in name_norm or name_norm in raw_name:
                        macro_id = int(entry["id"])
                        break

    if macro_id == 0:
        # Inferencia mínima de seguridad si el LLM devolvió un ID fuera de rango
        joined = " ".join(str(g).lower() for g in (fallback_raw_genres or []))
        if any(k in joined for k in ("metal", "djent", "doom", "thrash")):
            macro_id = 1
        elif any(k in joined for k in ("hip hop", "hip-hop", "rap", "trap")):
            macro_id = 5
        elif any(k in joined for k in ("techno", "house", "trance", "synthwave", "electronic", "idm", "drum and bass")):
            macro_id = 4
        elif any(k in joined for k in ("jazz", "bebop")):
            macro_id = 7
        elif any(k in joined for k in ("classical", "symphon", "orchestr")):
            macro_id = 10
        elif any(k in joined for k in ("folk", "acoustic", "country")):
            macro_id = 9
        elif any(k in joined for k in ("punk", "hardcore", "emo")):
            macro_id = 13
        elif any(k in joined for k in ("indie", "shoegaze", "post-rock", "post-punk")):
            macro_id = 14
        else:
            macro_id = 2

    macro_entry = MACRO_GENRE_BY_ID[macro_id]
    macro_name = str(macro_entry["name"])

    clean_subs: List[str] = []
    seen_subs: set[str] = set()
    raw_subs = parsed.get("clean_subgenres") if isinstance(parsed, dict) else []
    if isinstance(raw_subs, str):
        raw_subs = re.split(r"[,;|/]+", raw_subs)
    if isinstance(raw_subs, list):
        for s in raw_subs:
            cleaned = _clean_subgenre_label(str(s))
            if cleaned and cleaned.lower() not in seen_subs and cleaned.lower() != macro_name.lower():
                seen_subs.add(cleaned.lower())
                clean_subs.append(cleaned)
            if len(clean_subs) >= 3:
                break

    if not clean_subs:
        for fg in fallback_raw_genres or []:
            cleaned = _clean_subgenre_label(str(fg))
            if cleaned and cleaned.lower() not in seen_subs and cleaned.lower() != macro_name.lower():
                seen_subs.add(cleaned.lower())
                clean_subs.append(cleaned)
            if len(clean_subs) >= 2:
                break
    if not clean_subs:
        clean_subs = [macro_name]

    confidence = 0.85
    if isinstance(parsed, dict) and parsed.get("confidence") is not None:
        try:
            confidence = max(0.0, min(1.0, float(parsed["confidence"])))
        except Exception:
            confidence = 0.85

    rationale = ""
    if isinstance(parsed, dict) and parsed.get("rationale"):
        rationale = str(parsed.get("rationale") or "").strip()[:300]

    return macro_id, macro_name, clean_subs, confidence, rationale


def _build_album_genre_messages(album_item: Dict[str, Any]) -> List[Dict[str, str]]:
    raw_genres = ", ".join(album_item.get("raw_genres") or []) or "(sin tags previos)"
    titles = "; ".join(album_item.get("sample_titles") or []) or "(sin títulos)"
    year_str = str(album_item.get("year") or "desconocido")
    ac = album_item.get("acoustic_profile") or {}
    ac_parts = []
    if ac.get("bpm_median") is not None:
        ac_parts.append(f"BPM mediano={ac['bpm_median']}")
    if ac.get("harmonic_ratio_median") is not None:
        ac_parts.append(f"Armonicidad={ac['harmonic_ratio_median']}")
    if ac.get("dynamic_range_db_median") is not None:
        ac_parts.append(f"Rango dinámico={ac['dynamic_range_db_median']} dB")
    if ac.get("lufs_median") is not None:
        ac_parts.append(f"LUFS={ac['lufs_median']}")
    ac_line = ", ".join(ac_parts) if ac_parts else "sin métricas DSP"

    system_msg = (
        "Eres un musicólogo experto y curador de taxonomías musicales.\n"
        "Tu tarea es normalizar los metadatos de género ruidosos de un álbum en exactamente DOS NIVELES:\n"
        "1) Un `macro_genre_id` (1..16) y `macro_genre` de la lista canónica cerrada.\n"
        "2) De 1 a 3 `clean_subgenres` precisos y estándar (en inglés o término estilístico internacional limpio, ej. 'Progressive Metal', 'Synthwave', 'Boom Bap', 'Shoegaze', sin años, sin palabras basura como 'Seen Live', 'Favorite', 'Music', 'General').\n\n"
        "CATÁLOGO CERRADO DE 16 MACRO-GÉNEROS:\n"
        f"{_macro_genres_prompt_block()}\n\n"
        "Responde EXCLUSIVAMENTE con un objeto JSON válido con las claves: "
        "macro_genre_id, macro_genre, clean_subgenres, confidence, rationale (breve en español, máx 1 frase)."
    )
    user_msg = (
        f"Artista: {album_item.get('artist')}\n"
        f"Álbum: {album_item.get('album')}\n"
        f"Año: {year_str}\n"
        f"Pistas en álbum: {album_item.get('track_count', 0)}\n"
        f"Muestra de títulos: {titles}\n"
        f"Tags crudos existentes (ID3/Last.fm): {raw_genres}\n"
        f"Perfil acústico DSP: {ac_line}"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def classify_single_album_taxonomy(
    album_item: Dict[str, Any],
    *,
    base_url: str,
    model_name: str,
    client: Optional[httpx.Client] = None,
) -> Dict[str, Any]:
    """Clasifica un único álbum contra LM Studio devolviendo la taxonomía validada."""
    messages = _build_album_genre_messages(album_item)
    res = call_lmstudio_chat(
        messages,
        base_url=base_url,
        model_name=model_name,
        json_schema=_GENRE_TAXONOMY_JSON_SCHEMA,
        schema_name="album_genre_taxonomy",
        expect_json=True,
        temperature=0.15,
        max_tokens=280,
        reasoning_effort="none",
        timeout_sec=90.0,
        client=client,
        priority="batch",
    )
    parsed = extract_json_dict(res.get("content") or "")
    if parsed is None:
        raise ValueError("El modelo no devolvió un JSON válido para la taxonomía de género.")

    macro_id, macro_name, clean_subs, conf, rationale = _normalize_taxonomy_payload(
        parsed, album_item.get("raw_genres") or []
    )
    return {
        "macro_genre_id": macro_id,
        "macro_genre": macro_name,
        "clean_subgenres": clean_subs,
        "confidence": conf,
        "rationale": rationale,
        "model_used": res.get("model") or model_name,
    }


class GenreTaxonomyOrchestrator:
    """Orquestador pausable en segundo plano para saneamiento de géneros por álbum vía LM Studio."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._stop_requested = False
        self._active_elapsed_accum = 0.0
        self._active_tick_start: Optional[float] = None
        self._avg_ema: Optional[float] = None

        self._status: Dict[str, Any] = {
            "state": "IDLE",
            "is_running": False,
            "is_paused": False,
            "processed_albums": 0,
            "total_albums": 0,
            "classified_tracks": 0,
            "failed_albums": 0,
            "progress_pct": 0.0,
            "current_album": "",
            "model_used": "",
            "elapsed_seconds": 0.0,
            "avg_query_seconds": None,
            "eta_seconds": None,
            "last_error": None,
        }

    def _current_elapsed(self) -> float:
        total = self._active_elapsed_accum
        if self._active_tick_start is not None:
            total += max(0.0, time.perf_counter() - self._active_tick_start)
        return round(total, 1)

    def _record_item_duration(self, duration_sec: float) -> None:
        d = max(0.05, float(duration_sec))
        if self._avg_ema is None:
            self._avg_ema = d
        else:
            self._avg_ema = 0.25 * d + 0.75 * self._avg_ema

    def get_status(self, include_summary: bool = True, probe_llm: bool = False) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._status)
            if snap["is_running"]:
                snap["elapsed_seconds"] = self._current_elapsed()
            snap["avg_query_seconds"] = round(self._avg_ema, 2) if self._avg_ema is not None else None
            remaining = max(0, int(snap["total_albums"]) - int(snap["processed_albums"]))
            if snap["is_running"] and self._avg_ema is not None and remaining > 0:
                snap["eta_seconds"] = round(remaining * self._avg_ema, 1)
            else:
                snap["eta_seconds"] = 0.0 if snap["state"] == "COMPLETED" else None

        runtime = resolve_lmstudio_runtime(use_cache=not probe_llm)
        snap["llm_reachable"] = bool(runtime["reachable"])
        snap["llm_base_url"] = str(runtime.get("base_url") or "")
        snap["available_models"] = list(runtime["models"])
        if not snap["model_used"]:
            snap["model_used"] = str(runtime["model"] or "")
        if include_summary:
            snap["summary"] = get_genre_taxonomy_summary(self.db_path)
        return snap

    def start(
        self,
        *,
        force: bool = False,
        max_albums: Optional[int] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        concurrency: int = 1,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._status["is_running"]:
                return self.get_status(include_summary=True)

        runtime = resolve_lmstudio_runtime(base_url_override=base_url, model_override=model, use_cache=False)
        if not runtime["reachable"]:
            with self._lock:
                self._status["state"] = "ERROR"
                self._status["last_error"] = runtime["error"]
            raise RuntimeError(str(runtime["error"]))

        candidates = fetch_albums_for_genre_taxonomy(limit=max_albums, force=force, db_path=self.db_path)
        eff_conc = max(1, min(get_llm_max_concurrency(), int(concurrency or 1)))
        chosen_model = str(runtime["model"])
        active_url = str(runtime["base_url"])

        if not candidates:
            with self._lock:
                self._status.update(
                    {
                        "state": "COMPLETED",
                        "is_running": False,
                        "is_paused": False,
                        "processed_albums": 0,
                        "total_albums": 0,
                        "classified_tracks": 0,
                        "failed_albums": 0,
                        "progress_pct": 100.0,
                        "current_album": "",
                        "model_used": chosen_model,
                        "elapsed_seconds": 0.0,
                        "eta_seconds": 0.0,
                        "last_error": None,
                    }
                )
            return self.get_status(include_summary=True)

        with self._lock:
            self._stop_requested = False
            self._pause_event.set()
            self._active_elapsed_accum = 0.0
            self._active_tick_start = time.perf_counter()
            self._avg_ema = None
            self._status.update(
                {
                    "state": "RUNNING",
                    "is_running": True,
                    "is_paused": False,
                    "processed_albums": 0,
                    "total_albums": len(candidates),
                    "classified_tracks": 0,
                    "failed_albums": 0,
                    "progress_pct": 0.0,
                    "current_album": f"{candidates[0]['artist']} — {candidates[0]['album']}",
                    "model_used": chosen_model,
                    "elapsed_seconds": 0.0,
                    "eta_seconds": None,
                    "last_error": None,
                }
            )

        self._thread = threading.Thread(
            target=self._run_worker,
            args=(candidates, active_url, chosen_model, eff_conc),
            name="genre-taxonomy-worker",
            daemon=True,
        )
        self._thread.start()
        return self.get_status(include_summary=True)

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            if self._status["is_running"] and not self._status["is_paused"]:
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                    self._active_tick_start = None
                self._pause_event.clear()
                self._status["is_paused"] = True
                self._status["state"] = "PAUSED"
        return self.get_status(include_summary=True)

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            if self._status["is_running"] and self._status["is_paused"]:
                self._active_tick_start = time.perf_counter()
                self._pause_event.set()
                self._status["is_paused"] = False
                self._status["state"] = "RUNNING"
        return self.get_status(include_summary=True)

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            if self._status["is_running"]:
                self._stop_requested = True
                self._pause_event.set()
                self._status["state"] = "STOPPING"
        return self.get_status(include_summary=True)

    def _run_worker(
        self,
        candidates: List[Dict[str, Any]],
        base_url: str,
        model_name: str,
        concurrency: int,
    ) -> None:
        total = len(candidates)

        def _process_one(item: Dict[str, Any], shared_client: Optional[httpx.Client]) -> Tuple[int, str, float]:
            t_item = time.perf_counter()
            res = classify_single_album_taxonomy(
                item,
                base_url=base_url,
                model_name=model_name,
                client=shared_client,
            )
            save_album_genre_taxonomy_atomic(
                album_group_key=item["album_group_key"],
                artist=item["artist"],
                album=item["album"],
                track_ids=item["track_ids"],
                raw_genres=item.get("raw_genres") or [],
                macro_genre_id=res["macro_genre_id"],
                macro_genre=res["macro_genre"],
                clean_subgenres=res["clean_subgenres"],
                confidence=res["confidence"],
                llm_model=res["model_used"],
                rationale=res["rationale"],
                db_path=self.db_path,
            )
            return len(item["track_ids"]), f"{item['artist']} — {item['album']}", time.perf_counter() - t_item

        def _run_sequential_item(item: Dict[str, Any], shared_client: httpx.Client) -> None:
            wait_if_interactive_llm_busy(stop_check=lambda: self._stop_requested)
            if self._stop_requested:
                return
            label = f"{item['artist']} — {item['album']}"
            with self._lock:
                self._status["current_album"] = label
            try:
                n_tracks, _lbl, dt = _process_one(item, shared_client)
                with self._lock:
                    self._record_item_duration(dt)
                    self._status["processed_albums"] += 1
                    self._status["classified_tracks"] += n_tracks
                    self._status["progress_pct"] = round(
                        (self._status["processed_albums"] / total) * 100.0, 1
                    )
            except Exception as exc:
                logger.warning("Error clasificando género de álbum '%s': %s", label, exc)
                with self._lock:
                    self._status["processed_albums"] += 1
                    self._status["failed_albums"] += 1
                    self._status["last_error"] = str(exc)
                    self._status["progress_pct"] = round(
                        (self._status["processed_albums"] / total) * 100.0, 1
                    )

        try:
            with httpx.Client(
                timeout=httpx.Timeout(120.0, connect=5.0),
                headers=get_local_llm_auth_headers(),
            ) as shared_client:
                if concurrency <= 1:
                    for item in candidates:
                        while not self._pause_event.wait(timeout=0.25):
                            if self._stop_requested:
                                break
                        if self._stop_requested:
                            break
                        _run_sequential_item(item, shared_client)
                else:
                    # Ejecutar el primer álbum en solitario para disparar cualquier carga JIT del modelo
                    # en LM Studio sin provocar una condición de carrera entre peticiones concurrentes.
                    if candidates and not self._stop_requested:
                        while not self._pause_event.wait(timeout=0.25):
                            if self._stop_requested:
                                break
                        if not self._stop_requested:
                            _run_sequential_item(candidates[0], shared_client)

                    idx = 1
                    while idx < total and not self._stop_requested:
                        while not self._pause_event.wait(timeout=0.25):
                            if self._stop_requested:
                                break
                        if self._stop_requested:
                            break
                        batch = candidates[idx : idx + concurrency]
                        idx += len(batch)
                        with ThreadPoolExecutor(max_workers=concurrency) as pool:
                            futs = {pool.submit(_process_one, it, None): it for it in batch}
                            for fut in as_completed(futs):
                                it = futs[fut]
                                label = f"{it['artist']} — {it['album']}"
                                try:
                                    n_tracks, _lbl, dt = fut.result()
                                    with self._lock:
                                        self._record_item_duration(dt / max(1, concurrency))
                                        self._status["processed_albums"] += 1
                                        self._status["classified_tracks"] += n_tracks
                                        self._status["current_album"] = label
                                        self._status["progress_pct"] = round(
                                            (self._status["processed_albums"] / total) * 100.0, 1
                                        )
                                except Exception as exc:
                                    logger.warning("Error clasificando género de álbum '%s': %s", label, exc)
                                    with self._lock:
                                        self._status["processed_albums"] += 1
                                        self._status["failed_albums"] += 1
                                        self._status["last_error"] = str(exc)
                                        self._status["current_album"] = label
                                        self._status["progress_pct"] = round(
                                            (self._status["processed_albums"] / total) * 100.0, 1
                                        )
        finally:
            with self._lock:
                elapsed = self._current_elapsed()
                self._active_tick_start = None
                self._status["elapsed_seconds"] = elapsed
                self._status["is_running"] = False
                self._status["is_paused"] = False
                self._status["state"] = "STOPPED" if self._stop_requested else "COMPLETED"
                if not self._stop_requested:
                    self._status["progress_pct"] = 100.0
                    self._status["eta_seconds"] = 0.0


genre_taxonomy_orchestrator = GenreTaxonomyOrchestrator()
