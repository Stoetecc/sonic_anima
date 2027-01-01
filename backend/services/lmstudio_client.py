"""Cliente HTTP compartido para LM Studio (/v1/chat/completions) y servidores locales compatibles."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
import heapq
import json
import logging
import os
import re
import threading
import time
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Optional

import httpx

from services.chatbot_agent import (
    _is_openai_endpoint,
    _normalize_llm_url,
    get_local_llm_auth_headers,
    sanitize_llm_base_url,
)
from services.lyrics_llm_service import (
    _pick_server_model,
    _resolve_effective_num_ctx,
    get_lyrics_settings,
    probe_local_llm_server,
)

logger = logging.getLogger("sonic_anima.lmstudio_client")

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_TRANSIENT_HTTP_STATUSES = {500, 502, 503, 504}

LM_STUDIO_STANDARD_CONTEXT = 32768
LM_STUDIO_IDLE_TTL_SEC = 1800
_VERIFIED_MODEL_CACHE_TTL_SEC = 15.0
_VERIFIED_MODEL_CACHE_LOCK = threading.Lock()
_VERIFIED_MODEL_CACHE: Dict[tuple[str, str], tuple[float, int]] = {}


def _lmstudio_origin_url(base_url: str) -> str:
    norm = _normalize_llm_url(base_url).rstrip("/")
    if norm.lower().endswith("/v1"):
        return norm[:-3]
    return norm


def invalidate_lmstudio_model_cache(
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
) -> None:
    origin = _lmstudio_origin_url(base_url) if base_url else None
    with _VERIFIED_MODEL_CACHE_LOCK:
        if origin is None and model_name is None:
            _VERIFIED_MODEL_CACHE.clear()
            return
        for key in list(_VERIFIED_MODEL_CACHE.keys()):
            if (origin is None or key[0] == origin) and (model_name is None or key[1] == model_name):
                _VERIFIED_MODEL_CACHE.pop(key, None)


def _find_lmstudio_model_entry(models: List[Any], model_name: str) -> Optional[Dict[str, Any]]:
    for item in models:
        if not isinstance(item, dict):
            continue
        if (
            item.get("key") == model_name
            or item.get("id") == model_name
            or (isinstance(item.get("variants"), list) and model_name in item["variants"])
            or (
                isinstance(item.get("loaded_instances"), list)
                and any(isinstance(inst, dict) and inst.get("id") == model_name for inst in item["loaded_instances"])
            )
        ):
            return item
    return None


def _compute_context_targets(entry: Dict[str, Any], min_context: int) -> tuple[int, int]:
    desired = max(LM_STUDIO_STANDARD_CONTEXT, int(min_context or LM_STUDIO_STANDARD_CONTEXT))
    raw_max = entry.get("max_context_length")
    max_ctx = int(raw_max) if isinstance(raw_max, (int, float)) and raw_max > 0 else desired
    required = min(int(min_context or LM_STUDIO_STANDARD_CONTEXT), max_ctx)
    load_ctx = min(desired, max_ctx)
    return required, load_ctx


def _loaded_instance_contexts(entry: Dict[str, Any]) -> tuple[List[Dict[str, Any]], List[int]]:
    raw_instances = entry.get("loaded_instances")
    instances = [i for i in raw_instances if isinstance(i, dict)] if isinstance(raw_instances, list) else []
    ctxs = [
        int(i["config"]["context_length"])
        for i in instances
        if isinstance(i.get("config"), dict)
        and isinstance(i["config"].get("context_length"), (int, float))
        and i["config"]["context_length"] > 0
    ]
    return instances, ctxs


def _is_no_models_loaded_error(resp: Any) -> bool:
    if getattr(resp, "status_code", 200) != 400:
        return False
    detail = _extract_http_error_detail(resp).lower()
    return "no models loaded" in detail or ("model" in detail and "not loaded" in detail)


def _post_load_lmstudio_sync(
    http_client: Any,
    origin: str,
    model_name: str,
    context_length: int,
) -> Optional[int]:
    if not origin or not model_name or not callable(getattr(http_client, "post", None)):
        return None
    load_url = f"{origin}/api/v1/models/load"
    try:
        resp = http_client.post(
            load_url,
            json={
                "model": model_name,
                "context_length": context_length,
                "flash_attention": True,
            },
        )
        if getattr(resp, "status_code", 200) == 400:
            resp = http_client.post(
                load_url,
                json={"model": model_name, "context_length": context_length},
            )
        if getattr(resp, "status_code", 500) >= 400:
            return None
        actual = context_length
        try:
            body = resp.json()
            if isinstance(body, dict):
                cfg = body.get("config") or body.get("load_config") or {}
                raw_ctx = cfg.get("context_length") if isinstance(cfg, dict) else None
                if raw_ctx is None:
                    raw_ctx = body.get("context_length")
                if isinstance(raw_ctx, (int, float)) and raw_ctx > 0:
                    actual = int(raw_ctx)
        except Exception:
            pass
        with _VERIFIED_MODEL_CACHE_LOCK:
            _VERIFIED_MODEL_CACHE[(origin, model_name)] = (time.monotonic(), actual)
        return actual
    except Exception:
        return None


async def _post_load_lmstudio_async(
    async_client: Any,
    origin: str,
    model_name: str,
    context_length: int,
) -> Optional[int]:
    if not origin or not model_name or not callable(getattr(async_client, "post", None)):
        return None
    load_url = f"{origin}/api/v1/models/load"
    try:
        resp = await async_client.post(
            load_url,
            json={
                "model": model_name,
                "context_length": context_length,
                "flash_attention": True,
            },
        )
        if getattr(resp, "status_code", 200) == 400:
            resp = await async_client.post(
                load_url,
                json={"model": model_name, "context_length": context_length},
            )
        if getattr(resp, "status_code", 500) >= 400:
            return None
        actual = context_length
        try:
            body = resp.json()
            if isinstance(body, dict):
                cfg = body.get("config") or body.get("load_config") or {}
                raw_ctx = cfg.get("context_length") if isinstance(cfg, dict) else None
                if raw_ctx is None:
                    raw_ctx = body.get("context_length")
                if isinstance(raw_ctx, (int, float)) and raw_ctx > 0:
                    actual = int(raw_ctx)
        except Exception:
            pass
        with _VERIFIED_MODEL_CACHE_LOCK:
            _VERIFIED_MODEL_CACHE[(origin, model_name)] = (time.monotonic(), actual)
        return actual
    except Exception:
        return None


def force_load_lmstudio_model_sync(
    base_url: str,
    model_name: str,
    *,
    context_length: int = LM_STUDIO_STANDARD_CONTEXT,
    http_client: Optional[Any] = None,
) -> bool:
    if not _is_openai_endpoint(base_url) or not model_name:
        return False
    origin = _lmstudio_origin_url(base_url)
    invalidate_lmstudio_model_cache(origin, model_name)
    ctx = max(LM_STUDIO_STANDARD_CONTEXT, int(context_length or LM_STUDIO_STANDARD_CONTEXT))
    if http_client is not None:
        return _post_load_lmstudio_sync(http_client, origin, model_name, ctx) is not None
    with httpx.Client(
        timeout=httpx.Timeout(120.0, connect=8.0),
        headers=get_local_llm_auth_headers(),
    ) as tmp_client:
        return _post_load_lmstudio_sync(tmp_client, origin, model_name, ctx) is not None


async def force_load_lmstudio_model_async(
    base_url: str,
    model_name: str,
    *,
    context_length: int = LM_STUDIO_STANDARD_CONTEXT,
    async_client: Optional[Any] = None,
) -> bool:
    if not _is_openai_endpoint(base_url) or not model_name:
        return False
    origin = _lmstudio_origin_url(base_url)
    invalidate_lmstudio_model_cache(origin, model_name)
    ctx = max(LM_STUDIO_STANDARD_CONTEXT, int(context_length or LM_STUDIO_STANDARD_CONTEXT))
    if async_client is not None:
        return (await _post_load_lmstudio_async(async_client, origin, model_name, ctx)) is not None
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(120.0, connect=8.0),
        headers=get_local_llm_auth_headers(),
    ) as tmp_client:
        return (await _post_load_lmstudio_async(tmp_client, origin, model_name, ctx)) is not None


def ensure_lmstudio_model_loaded_sync(
    base_url: str,
    model_name: str,
    *,
    context_length: int = LM_STUDIO_STANDARD_CONTEXT,
    http_client: Optional[Any] = None,
) -> Optional[int]:
    """Garantiza de forma idempotente que `model_name` esté cargado en LM Studio con contexto >= estándar."""
    if not _is_openai_endpoint(base_url) or not model_name:
        return None
    origin = _lmstudio_origin_url(base_url)
    min_ctx = max(1, int(context_length or LM_STUDIO_STANDARD_CONTEXT))
    cache_key = (origin, model_name)
    with _VERIFIED_MODEL_CACHE_LOCK:
        cached = _VERIFIED_MODEL_CACHE.get(cache_key)
        if cached and (time.monotonic() - cached[0]) < _VERIFIED_MODEL_CACHE_TTL_SEC and cached[1] >= min_ctx:
            return cached[1]

    if http_client is not None and not callable(getattr(http_client, "get", None)):
        return None

    def _run(client_obj: Any) -> Optional[int]:
        try:
            resp = client_obj.get(f"{origin}/api/v1/models")
            if getattr(resp, "status_code", 500) >= 400:
                return None
            payload = resp.json()
        except Exception:
            return None
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return None
        entry = _find_lmstudio_model_entry(models, model_name)
        if entry is None:
            return None
        required_ctx, load_ctx = _compute_context_targets(entry, min_ctx)
        instances, ctxs = _loaded_instance_contexts(entry)
        if instances:
            if not ctxs:
                with _VERIFIED_MODEL_CACHE_LOCK:
                    _VERIFIED_MODEL_CACHE[cache_key] = (time.monotonic(), load_ctx)
                return load_ctx
            best_ctx = max(ctxs)
            if best_ctx >= required_ctx:
                with _VERIFIED_MODEL_CACHE_LOCK:
                    _VERIFIED_MODEL_CACHE[cache_key] = (time.monotonic(), best_ctx)
                return best_ctx
            for inst in instances:
                inst_id = inst.get("id")
                if not inst_id:
                    continue
                try:
                    client_obj.post(
                        f"{origin}/api/v1/models/unload",
                        json={"instance_id": str(inst_id)},
                    )
                except Exception:
                    pass
        return _post_load_lmstudio_sync(client_obj, origin, model_name, load_ctx)

    if http_client is not None:
        return _run(http_client)
    with httpx.Client(
        timeout=httpx.Timeout(120.0, connect=5.0),
        headers=get_local_llm_auth_headers(),
    ) as tmp_client:
        return _run(tmp_client)


async def ensure_lmstudio_model_loaded_async(
    base_url: str,
    model_name: str,
    *,
    context_length: int = LM_STUDIO_STANDARD_CONTEXT,
    async_client: Optional[Any] = None,
) -> Optional[int]:
    """Versión asíncrona idempotente de `ensure_lmstudio_model_loaded_sync`."""
    if not _is_openai_endpoint(base_url) or not model_name:
        return None
    origin = _lmstudio_origin_url(base_url)
    min_ctx = max(1, int(context_length or LM_STUDIO_STANDARD_CONTEXT))
    cache_key = (origin, model_name)
    with _VERIFIED_MODEL_CACHE_LOCK:
        cached = _VERIFIED_MODEL_CACHE.get(cache_key)
        if cached and (time.monotonic() - cached[0]) < _VERIFIED_MODEL_CACHE_TTL_SEC and cached[1] >= min_ctx:
            return cached[1]

    if async_client is not None and not callable(getattr(async_client, "get", None)):
        return None

    async def _run(client_obj: Any) -> Optional[int]:
        try:
            resp = await client_obj.get(f"{origin}/api/v1/models")
            if getattr(resp, "status_code", 500) >= 400:
                return None
            payload = resp.json()
        except Exception:
            return None
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return None
        entry = _find_lmstudio_model_entry(models, model_name)
        if entry is None:
            return None
        required_ctx, load_ctx = _compute_context_targets(entry, min_ctx)
        instances, ctxs = _loaded_instance_contexts(entry)
        if instances:
            if not ctxs:
                with _VERIFIED_MODEL_CACHE_LOCK:
                    _VERIFIED_MODEL_CACHE[cache_key] = (time.monotonic(), load_ctx)
                return load_ctx
            best_ctx = max(ctxs)
            if best_ctx >= required_ctx:
                with _VERIFIED_MODEL_CACHE_LOCK:
                    _VERIFIED_MODEL_CACHE[cache_key] = (time.monotonic(), best_ctx)
                return best_ctx
            for inst in instances:
                inst_id = inst.get("id")
                if not inst_id:
                    continue
                try:
                    await client_obj.post(
                        f"{origin}/api/v1/models/unload",
                        json={"instance_id": str(inst_id)},
                    )
                except Exception:
                    pass
        return await _post_load_lmstudio_async(client_obj, origin, model_name, load_ctx)

    if async_client is not None:
        return await _run(async_client)
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(120.0, connect=5.0),
        headers=get_local_llm_auth_headers(),
    ) as tmp_client:
        return await _run(tmp_client)


def get_llm_max_concurrency() -> int:
    """Devuelve la concurrencia máxima permitida contra LM Studio (1 por defecto en producción)."""
    raw = os.environ.get("SONIC_ANIMA_LLM_MAX_CONCURRENCY", "1").strip()
    try:
        return max(1, min(8, int(raw)))
    except ValueError:
        return 1


class _LLMPriorityGate:
    """Cola de prioridad compartida para serializar llamadas al slot único de LM Studio.

    Prioridad 0 = 'interactive' (chatbot, advisor, followups).
    Prioridad 1 = 'batch' (análisis de letras, álbumes, taxonomía).
    """

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._active = 0
        self._interactive_active = 0
        self._seq = 0
        self._waiters: List[tuple[int, int]] = []

    def _publish_interactive_busy(self, active: bool) -> None:
        try:
            from services.ipc_manager import publish_telemetry

            publish_telemetry(
                "llm_interactive_busy",
                {"active": bool(active), "ts": time.time()},
            )
        except Exception:
            pass

    def acquire(self, priority: str = "batch", timeout: Optional[float] = None) -> bool:
        prio_num = 0 if priority == "interactive" else 1
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        with self._cond:
            self._seq += 1
            ticket = (prio_num, self._seq)
            heapq.heappush(self._waiters, ticket)
            try:
                while True:
                    max_conc = get_llm_max_concurrency()
                    if self._active < max_conc and self._waiters and self._waiters[0] == ticket:
                        heapq.heappop(self._waiters)
                        self._active += 1
                        if prio_num == 0:
                            self._interactive_active += 1
                            if self._interactive_active == 1:
                                self._publish_interactive_busy(True)
                        return True
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            self._waiters.remove(ticket)
                            heapq.heapify(self._waiters)
                            return False
                        self._cond.wait(timeout=rem)
                    else:
                        self._cond.wait(timeout=1.0)
            except BaseException:
                if ticket in self._waiters:
                    self._waiters.remove(ticket)
                    heapq.heapify(self._waiters)
                raise

    def release(self, priority: str = "batch") -> None:
        prio_num = 0 if priority == "interactive" else 1
        with self._cond:
            self._active = max(0, self._active - 1)
            if prio_num == 0:
                self._interactive_active = max(0, self._interactive_active - 1)
                if self._interactive_active == 0:
                    self._publish_interactive_busy(False)
            self._cond.notify_all()


_LLM_PRIORITY_GATE = _LLMPriorityGate()


def wait_if_interactive_llm_busy(
    stop_check: Optional[Callable[[], bool]] = None,
    max_wait_sec: float = 60.0,
) -> None:
    """Pausa brevemente un lote batch si el proceso web tiene una consulta interactiva activa."""
    deadline = time.monotonic() + max_wait_sec
    while time.monotonic() < deadline:
        if stop_check and stop_check():
            return
        try:
            from services.ipc_manager import read_telemetry

            t = read_telemetry("llm_interactive_busy", max_age_sec=20.0)
            if not t or not t.get("active"):
                return
        except Exception:
            return
        time.sleep(0.3)


@contextmanager
def llm_priority_slot(
    priority: str = "batch",
    stop_check: Optional[Callable[[], bool]] = None,
) -> Iterator[None]:
    """Reserva un slot de ejecución contra el servidor LLM local respetando prioridad interactiva."""
    if priority == "batch":
        wait_if_interactive_llm_busy(stop_check=stop_check)
    _LLM_PRIORITY_GATE.acquire(priority=priority)
    try:
        yield
    finally:
        _LLM_PRIORITY_GATE.release(priority=priority)


@asynccontextmanager
async def async_llm_priority_slot(priority: str = "interactive") -> AsyncIterator[None]:
    """Versión asíncrona cancellation-safe de llm_priority_slot (evita deadlocks ante desconexión SSE)."""
    cancelled_evt = threading.Event()
    acquired_state = {"held": False}

    def _acquire_safe() -> bool:
        while not cancelled_evt.is_set():
            if _LLM_PRIORITY_GATE.acquire(priority=priority, timeout=0.5):
                if cancelled_evt.is_set():
                    _LLM_PRIORITY_GATE.release(priority=priority)
                    return False
                acquired_state["held"] = True
                return True
        return False

    try:
        got = await asyncio.to_thread(_acquire_safe)
    except BaseException:
        cancelled_evt.set()
        if acquired_state["held"]:
            acquired_state["held"] = False
            _LLM_PRIORITY_GATE.release(priority=priority)
        raise

    if not got:
        raise asyncio.CancelledError()

    try:
        yield
    finally:
        if acquired_state["held"]:
            acquired_state["held"] = False
            _LLM_PRIORITY_GATE.release(priority=priority)


def _extract_http_error_detail(resp: Any) -> str:
    """Extrae de forma segura un mensaje legible del cuerpo de error HTTP."""
    detail = ""
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or err.get("error") or err.get("detail") or "")
            elif isinstance(err, str):
                detail = err
            if not detail:
                detail = str(data.get("message") or data.get("detail") or "")
    except Exception:
        pass

    if not detail:
        try:
            raw_text = getattr(resp, "text", "")
            if isinstance(raw_text, str):
                detail = raw_text
        except Exception:
            detail = ""

    detail = re.sub(r"\s+", " ", str(detail or "")).strip()
    if len(detail) > 320:
        detail = detail[:317] + "..."
    return detail


def _raise_for_lmstudio_status(resp: Any, endpoint_url: str) -> None:
    """Lanza un error descriptivo incluyendo el mensaje devuelto por LM Studio si existe."""
    if getattr(resp, "status_code", 200) >= 400:
        detail = _extract_http_error_detail(resp)
        if detail:
            raise RuntimeError(f"Error HTTP {resp.status_code} de LM Studio ({endpoint_url}): {detail}")
        resp.raise_for_status()


def _post_with_transient_retry(
    http_client: httpx.Client,
    endpoint_url: str,
    payload: Dict[str, Any],
    *,
    max_retries: int,
    retry_backoff_sec: float,
) -> Any:
    """Ejecuta POST reintentando errores HTTP 5xx transitorios (p.ej. carga JIT en curso)."""
    retries = max(0, int(max_retries))
    for attempt in range(retries + 1):
        resp = http_client.post(endpoint_url, json=payload)
        if resp.status_code not in _TRANSIENT_HTTP_STATUSES or attempt >= retries:
            return resp
        detail = _extract_http_error_detail(resp)
        wait_sec = max(0.0, float(retry_backoff_sec)) * (2 ** attempt)
        logger.warning(
            "Respuesta transitoria HTTP %s desde %s (intento %d/%d)%s; reintentando en %.2fs",
            resp.status_code,
            endpoint_url,
            attempt + 1,
            retries + 1,
            f": {detail}" if detail else "",
            wait_sec,
        )
        if wait_sec > 0.0:
            time.sleep(wait_sec)
    return resp  # pragma: no cover


def resolve_lmstudio_runtime(
    base_url_override: Optional[str] = None,
    model_override: Optional[str] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Resuelve la URL activa, disponibilidad y modelo seleccionado en LM Studio / Ollama."""
    settings = get_lyrics_settings()
    target_url = (
        sanitize_llm_base_url(base_url_override or settings.get("ollama_base_url") or "http://localhost:1234/v1")
        or "http://localhost:1234/v1"
    )
    configured_model = (settings.get("ollama_model") or "qwen/qwen3.5-9b").strip()

    reachable, models, active_url = probe_local_llm_server(target_url, use_cache=use_cache)
    if not reachable or not models:
        return {
            "reachable": False,
            "base_url": active_url or target_url,
            "model": model_override or configured_model,
            "models": [],
            "error": (
                f"Servidor de LM Studio / Ollama no accesible o sin modelos disponibles en {active_url or target_url}. "
                "Inicia el servidor y carga un modelo LLM para continuar."
            ),
        }

    chosen = _pick_server_model(model_override, configured_model, models)
    return {
        "reachable": True,
        "base_url": active_url,
        "model": chosen,
        "models": list(models),
        "error": None,
    }


def strip_thinking_tags(text: str) -> str:
    """Elimina bloques <think>...</think> emitidos por modelos con razonamiento explícito."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", str(text))
    # Si quedó un <think> abierto sin cerrar al truncarse
    if "<think>" in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        if "</think>" not in cleaned.lower()[idx:]:
            cleaned = cleaned[:idx]
    return cleaned.strip()


def extract_json_dict(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extrae el primer objeto JSON válido de una respuesta LLM limpiando fences y <think>."""
    cleaned = strip_thinking_tags(raw_text)
    if not cleaned:
        return None

    candidates: List[str] = []
    fence_match = _JSON_FENCE_RE.search(cleaned)
    if fence_match:
        candidates.append(fence_match.group(1).strip())
    candidates.append(cleaned)

    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    # Escaneo balanceado de llaves en caso de texto envolvente
    for cand in candidates:
        start = cand.find("{")
        while start != -1:
            depth = 0
            in_str = False
            escape = False
            for pos in range(start, len(cand)):
                ch = cand[pos]
                if escape:
                    escape = False
                    continue
                if ch == "\\":
                    if in_str:
                        escape = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = cand[start : pos + 1]
                        try:
                            parsed = json.loads(snippet)
                            if isinstance(parsed, dict):
                                return parsed
                        except Exception:
                            break
            start = cand.find("{", start + 1)
    return None


def call_lmstudio_chat(
    messages: List[Dict[str, str]],
    *,
    base_url: str,
    model_name: str,
    json_schema: Optional[Dict[str, Any]] = None,
    schema_name: str = "structured_output",
    expect_json: bool = False,
    temperature: float = 0.2,
    max_tokens: int = 700,
    reasoning_effort: Optional[str] = "none",
    num_ctx: Optional[int] = None,
    timeout_sec: float = 180.0,
    max_retries: int = 2,
    retry_backoff_sec: float = 1.5,
    client: Optional[httpx.Client] = None,
    priority: str = "batch",
) -> Dict[str, Any]:
    """Ejecuta una llamada chat a LM Studio (/v1/chat/completions) u Ollama (/api/chat) con Structured Outputs opcional."""
    url = _normalize_llm_url(base_url)
    eff_num_ctx = _resolve_effective_num_ctx(num_ctx)
    t0 = time.perf_counter()

    def _execute(http_client: httpx.Client) -> Dict[str, Any]:
        if not _is_openai_endpoint(url):
            ollama_url = f"{url}/api/chat"
            payload: Dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": float(temperature),
                    "num_predict": int(max_tokens),
                    "num_ctx": eff_num_ctx,
                },
            }
            if json_schema is not None:
                payload["format"] = json_schema
            elif expect_json:
                payload["format"] = "json"
            if reasoning_effort == "none":
                payload["think"] = False

            resp = _post_with_transient_retry(
                http_client,
                ollama_url,
                payload,
                max_retries=max_retries,
                retry_backoff_sec=retry_backoff_sec,
            )
            if resp.status_code in (400, 422) and "think" in payload:
                retry_p = {k: v for k, v in payload.items() if k != "think"}
                resp = _post_with_transient_retry(
                    http_client,
                    ollama_url,
                    retry_p,
                    max_retries=max_retries,
                    retry_backoff_sec=retry_backoff_sec,
                )
            if resp.status_code in (400, 422) and isinstance(payload.get("format"), dict):
                retry_p = {k: v for k, v in payload.items() if k != "think"}
                retry_p["format"] = "json"
                resp = _post_with_transient_retry(
                    http_client,
                    ollama_url,
                    retry_p,
                    max_retries=max_retries,
                    retry_backoff_sec=retry_backoff_sec,
                )
            if resp.status_code == 200:
                data = resp.json()
                content = str((data.get("message") or {}).get("content") or "")
                return {
                    "content": strip_thinking_tags(content),
                    "finish_reason": "length" if data.get("done_reason") == "length" else "stop",
                    "model": model_name,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
            if resp.status_code not in (404, 405):
                _raise_for_lmstudio_status(resp, ollama_url)

        # Endpoint OpenAI-compatible / LM Studio
        ensure_lmstudio_model_loaded_sync(
            url,
            model_name,
            context_length=eff_num_ctx,
            http_client=http_client,
        )
        oai_url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"
        oai_payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "ttl": LM_STUDIO_IDLE_TTL_SEC,
        }
        if reasoning_effort is not None:
            oai_payload["reasoning_effort"] = reasoning_effort
        if json_schema is not None:
            oai_payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            }

        resp_oai = _post_with_transient_retry(
            http_client,
            oai_url,
            oai_payload,
            max_retries=max_retries,
            retry_backoff_sec=retry_backoff_sec,
        )
        if _is_no_models_loaded_error(resp_oai):
            if force_load_lmstudio_model_sync(
                url,
                model_name,
                context_length=eff_num_ctx,
                http_client=http_client,
            ):
                resp_oai = _post_with_transient_retry(
                    http_client,
                    oai_url,
                    oai_payload,
                    max_retries=max_retries,
                    retry_backoff_sec=retry_backoff_sec,
                )
        if resp_oai.status_code in (400, 422) and "ttl" in oai_payload:
            detail_low = _extract_http_error_detail(resp_oai).lower()
            if "ttl" in detail_low or "unrecognized key" in detail_low:
                oai_payload = {k: v for k, v in oai_payload.items() if k != "ttl"}
                resp_oai = _post_with_transient_retry(
                    http_client,
                    oai_url,
                    oai_payload,
                    max_retries=max_retries,
                    retry_backoff_sec=retry_backoff_sec,
                )
        if resp_oai.status_code in (400, 422) and "reasoning_effort" in oai_payload:
            oai_payload = {k: v for k, v in oai_payload.items() if k != "reasoning_effort"}
            resp_oai = _post_with_transient_retry(
                http_client,
                oai_url,
                oai_payload,
                max_retries=max_retries,
                retry_backoff_sec=retry_backoff_sec,
            )
        if resp_oai.status_code in (400, 422) and "response_format" in oai_payload:
            oai_payload = {k: v for k, v in oai_payload.items() if k != "response_format"}
            resp_oai = _post_with_transient_retry(
                http_client,
                oai_url,
                oai_payload,
                max_retries=max_retries,
                retry_backoff_sec=retry_backoff_sec,
            )

        _raise_for_lmstudio_status(resp_oai, oai_url)
        body = resp_oai.json()
        choices = body.get("choices") or []
        content = ""
        finish_reason = "stop"
        if choices:
            content = str((choices[0].get("message") or {}).get("content") or "")
            finish_reason = "length" if choices[0].get("finish_reason") == "length" else "stop"

        return {
            "content": strip_thinking_tags(content),
            "finish_reason": finish_reason,
            "model": str(body.get("model") or model_name),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    with llm_priority_slot(priority=priority):
        if client is not None:
            return _execute(client)
        with httpx.Client(
            timeout=httpx.Timeout(timeout_sec, connect=8.0),
            headers=get_local_llm_auth_headers(),
        ) as tmp_client:
            return _execute(tmp_client)
