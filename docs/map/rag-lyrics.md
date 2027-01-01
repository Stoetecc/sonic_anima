---
status: verified
verified_at: 2026-12-06
commit: 9922e00
---
# Letras, RAG Tri-Modal, Chatbot Agente y LLM Local

Mapa del subsistema de letras, búsqueda semántica/acústica, análisis LLM y gestión de VRAM.

---

## 1. Piezas y Responsabilidades

| Componente | Archivo y ancla | Qué hace |
| :--- | :--- | :--- |
| **Cliente LLM local** | `backend/services/lmstudio_client.py:200` (`call_lmstudio_chat`) | Habla con LM Studio (`localhost:1234/v1`) / Ollama; limpia `<think>` (`strip_thinking_tags`, `lmstudio_client.py:130`) y parsea JSON estricto (`extract_json_dict`, `lmstudio_client.py:143`). |
| **Motor Neural RAG** | `backend/services/neural_rag_engine.py` | Carga y precalienta `intfloat/multilingual-e5-base` (`ensure_e5_loaded`, `:138`), `BAAI/bge-reranker-v2-m3` (`ensure_reranker_loaded`, `:191`), matriz CLAP centrada (`build_centered_clap_matrix_and_prototypes`, `:682`) y scoring acústico (`score_acoustic_query`, `:997`). |
| **Chatbot Agente SSE** | `backend/services/chatbot_agent.py` | `LibraryAgentToolbox` (`:629`) expone tools híbridas (resolución de entidades `:992`, búsqueda híbrida `:1098`, stats `:2256`, similitud/contraste `:2304`, comparación `:2521`, letra completa `:2586`). Streaming en `stream_agentic_lyrics_chat` (`:3472`) con fallback XML `<tool_call>` automático. |
| **Captura y análisis LLM** | `backend/services/lyrics_service.py`, `backend/services/lyrics_llm_service.py` | Captura local/LRCLIB, FTS5 (`track_lyrics_fts`), análisis semántico por pista y álbum, y 16 macro-temas canónicos + sub-temas. |
| **Endpoints FastAPI** | `backend/main.py:1258-1710` | Captura, análisis LLM, búsqueda FTS5/híbrida y SSE `lyrics_rag_chat_stream_endpoint` (`backend/main.py:1655`). |

---

## 2. Invariantes Críticos

1. **Sin fallback heurístico silencioso**: las funciones LLM (`lyrics_llm_service.py`, `genre_taxonomy_service.py`, `discover_advisor_service.py`, `chatbot_agent.py`) deben exigir un modelo real activo en LM Studio/Ollama; si no está disponible, devolver error explícito en lugar de inventar etiquetas heurísticas.
2. **Streaming SSE limpio**: `lyrics_rag_chat_stream_endpoint` (`backend/main.py:1655`) depende de que `_SelectiveGZipMiddleware` (`backend/main.py:248`) excluya rutas `/stream` y de que `_strip_non_answer_blocks` (`chatbot_agent.py:215`) limpie bloques `<think>` / tool-calls en vivo.
3. **Gestión de VRAM**: cuando LM Studio comparte una GPU de **12 GB VRAM** (`127.0.0.1:1234`, contexto `32768`, `flash_attention: true`), `lmstudio_client.py` verifica y carga proactivamente vía `GET /api/v1/models` y `POST /api/v1/models/load` (caché de 15 s + fallback reactivo ante `HTTP 400 No models loaded`). Por ello `neural_rag_engine.py` conmuta E5/Reranker automáticamente a CPU en GPUs `< 16 GB` (`SONIC_ANIMA_RAG_DEVICE=auto|cpu|cuda`) y `audio_llm_service.py` activa 4-bit NF4 en `< 18 GB` (`SONIC_ANIMA_AUDIO_LAB_QUANT`). No mantener modelos pesados duplicados ni omitir la descarga explícita en AudioLab (`unload_audio_lab_model`, `backend/main.py:1107`).

---

## 3. Impacto al Modificar

- **Afecta a**: cambiar el formato de eventos SSE en `stream_agentic_lyrics_chat` (`chatbot_agent.py:3472`) o los DTOs de `LyricsChatRequest` / pistas emparejadas (`serialize_matched_track`, `chatbot_agent.py:182`) impacta directamente a `frontend/src/api/client.ts` y `frontend/src/components/LyricsTab/LyricsTab.tsx`.
- **NO afecta a**: cambios en prompts o tools del chatbot no alteran los embeddings guardados en `music_library.db` ni las proyecciones 3D de `projection_engine.py`.
- **Tests relevantes**: `backend/tests/test_lyrics_system.py`, `backend/tests/test_retag_lyrics.py`, `backend/tests/test_lmstudio_features.py`.
