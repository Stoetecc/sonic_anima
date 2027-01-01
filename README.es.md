# Sonic Anima

**Redescubre la música que ya tienes.**

> **Idiomas:** [English](README.md) · [Español](README.es.md) · **Licencia:** [MIT](LICENSE)

Si tienes miles de canciones guardadas en un disco duro o en un NAS, lo más probable es que acabes escuchando siempre las mismas. Sonic Anima es una aplicación que instalas en tu propio ordenador y que "escucha" toda tu colección —cómo suena cada canción y de qué hablan sus letras— para convertirlo en formas útiles y divertidas de volver a disfrutarla:

- 💬 **Habla con tu biblioteca.** Pregunta cosas como *"canciones tristes sobre dejar tu casa"* o *"algo parecido a este disco, pero más tranquilo"*, y un asistente de IA te responde con las canciones que tienes de verdad.
- 🌌 **Explora tu música como una galaxia en 3D.** Cada canción es una estrella y las que suenan parecido quedan cerca, así que puedes pasearte por ella y toparte con rincones olvidados de tu colección.
- 💎 **Recupera joyas olvidadas y encuentra nuevos favoritos.** Recibe sugerencias de tus propias estanterías que llevas años sin poner, además de artistas y lanzamientos nuevos que probablemente te encanten, con previews de 30 segundos y enlaces para comprarlos en calidad lossless.
- 📖 **Entiende tus discos.** Lee de qué trata realmente cada canción y cada álbum conceptual, y navega tu biblioteca por temas (amor, pérdida, rebeldía…) y géneros.
- 🎛️ **Haz de DJ y pon orden.** Crea transiciones suaves entre dos canciones cualesquiera o detecta duplicados y versiones alternativas sin tocar tus archivos.

**Privada por diseño:** todo se ejecuta en local. Tus archivos, tu historial de escuchas y los modelos de IA se quedan en tu máquina; servicios online como Last.fm, Plex o MusicBrainz son totalmente opcionales.

**¿Para quién es?** Para amantes de la música con una biblioteca local grande (`FLAC`, `WAV`, `MP3`; probada con ~30.000 pistas) que quieren algo más que un reproductor. Funciona mejor en un PC con Windows, GPU NVIDIA y un servidor LLM local ([LM Studio](https://lmstudio.ai/) u [Ollama](https://ollama.com/)).

<details>
<summary><b>Por dentro</b></summary>

Sonic Anima es una plataforma local y autoalojada de **Curaduría Musical con IA, RAG Tri-Modal y Constelaciones Acústicas 3D**: FastAPI + un worker de cómputo GPU aislado, SQLite (WAL + FTS5), embeddings de audio MERT / LAION-CLAP, embeddings líricos E5 multilingües con reranker, UMAP + HDBSCAN y un frontend React + Three.js (GLSL). El desglose técnico completo está a continuación.

</details>

---

## Funcionalidades por Módulo

1. **Lírica, Temas Semánticos y Agente RAG Tri-Modal (`LyricsTab`)**:
   - Captura de letras sincronizadas/planas desde archivos `.lrc` / `.txt`, etiquetas embebidas y **LRCLIB**.
   - Análisis semántico por pista y **arcos narrativos de álbumes conceptuales** con LLM local (**LM Studio** u **Ollama** vía `/v1`, con limpieza automática de `<think>` y sin fallbacks heurísticos silenciosos).
   - **16 macro-temas canónicos** con clustering jerárquico de sub-temas y filtros por macro-género canónico.
   - **Chatbot Agente RAG Tri-Modal** que combina `intfloat/multilingual-e5-base` (768D), vectores acústicos `LAION-CLAP` centrados (512D), `BAAI/bge-reranker-v2-m3`, SQLite **FTS5 BM25**, *tool-calling* (con respaldo XML `<tool_call>`) y streaming SSE limpio.
2. **Descubrimiento Híbrido, Novedades y Wishlist (`DiscoverTab`)**:
   - *En tu librería* y *Joyas Olvidadas* cruzando grafo colaborativo de Last.fm, vectores de gusto acústico MERT/CLAP, scrobbles de Last.fm y valoraciones Plex independientes.
   - *Fuera de tu librería* con previews oficiales de 30s de **Deezer / iTunes** (sin evasión de DRM), portadas externas, drawer de detalle y enlaces directos a tiendas lossless (Bandcamp, Qobuz, 7digital, HDtracks).
   - *Radar de Novedades* (*Out Now* y *Coming Soon*) detectando automáticamente los lanzamientos que ya tienes en disco.
   - *Wishlist* con reconciliación automática al reescanear la biblioteca y exportación `.m3u8`.
   - **Asesor IA bajo demanda** con briefings y explicaciones personalizadas vía tu LLM local.
3. **Explorador de Constelaciones 3D (`VisualizerTab`)**:
   - Nube de puntos WebGL (**Three.js**) con shaders GLSL personalizados para ~30.000 pistas en una sola llamada de dibujado.
   - Dos modos espaciales: `umap` sobre `ultra_hybrid` (`MERT-v1-330M` 1024D + `LAION-CLAP` 512D + DSP) con escalado `robust` y **HDBSCAN**, o ejes acústicos manuales (`manual`).
   - **5 lentes de color**: `constellations`, `fourth_dimension`, `macro_genre`, `lyric_theme` y `listening_heatmap`.
   - Inspector lateral con reproductor HTTP 206, forma de onda y salto directo al Chatbot IA.
4. **Experimentos y Laboratorio Audio-LLM (`ExperimentsTab`)**:
   - *Puente Sonoro (A → B)*: genera transiciones suaves combinando MERT, CLAP, DSP, BPM, Camelot y letras.
   - *Instrumentación & Mezcla (`AudioLabTab`)*: auditoría puntual bajo demanda con Audio-LLM en GPU (`Qwen2-Audio-7B-Instruct`, `MOSS-Music-8B` o modo híbrido DSP) con carga/descarga explícita de VRAM.
   - *Auditor de Duplicados Acústicos*: análisis de solo lectura para detectar transcodes, directos, remixes y gemelos sónicos.
5. **Pipeline Maestro y Taxonomía de Géneros IA (`AnalysisTab`)**:
   - **Arquitectura aislada en 2 procesos** (`FastAPI Web` + `Compute Worker` sobre un bus SQLite IPC independiente) con presets `FAST` y `DEEP`, **Beat This!** (beat/downbeat tracking), enriquecimiento MusicBrainz/Last.fm, sincronización Last.fm/Plex/**Traza** y taxonomía jerárquica de géneros con IA.
   - **API de Exportación Read-Only (`/api/export/v1/*`)** protegida por token Bearer en tiempo constante (`SONIC_ANIMA_EXPORT_TOKEN`).
   - **Caché local estricta de carátulas embebidas** (WebP compactas deduplicadas por SHA-1, separadas por completo de las portadas externas de Descubrimiento).

---

## Arquitectura

```mermaid
flowchart LR
  UI["React 18 + TypeScript + Three.js (GLSL)"] <-->|"HTTP / SSE (sin GZip en /stream)"| API["Servidor FastAPI (:8000)"]
  API <-->|"Bus IPC SQLite (ipc_bus.db)"| WRK["Compute Worker (BELOW_NORMAL / P-Cores)"]
  API <-->|"WAL Lectura/Escritura"| DB[("SQLite (music_library.db + FTS5)")]
  WRK <-->|"DSP / MERT / CLAP / Beat This! / UMAP"| DB
  API <-->|"OpenAI /v1 + SSE"| LLM["LLM Local (LM Studio / Ollama)"]
  API <-->|"Sync Opcional"| EXT["Traza / Last.fm / Plex / LRCLIB / MB / Deezer / iTunes"]
  RO["Consumidores RO Externos"] -->|"Bearer Token / ?mode=ro"| API
```

### Detalles Técnicos Clave
- **Doble Base de Datos Aislada**: `ipc_bus.db` separa comandos/telemetría del worker de `music_library.db` para evitar contención WAL durante lotes pesados de CPU/GPU.
- **Identidad Estable de Archivos**: usa `partial_hash` BLAKE2b de 128 bits (primeros/últimos 64 KB + tamaño) para conservar valoraciones, scrobbles, letras y embeddings ante renombrados o movimientos de carpetas.
- **Separación Plex vs. Last.fm**: las estrellas (`0.0–5.0★`) y `plex_view_count` son independientes de los scrobbles de Last.fm (`user_play_count`).
- **Rate Limits Respetados**: 1 req/s en MusicBrainz, 0.25 s en Last.fm y limitadores dedicados para Deezer/iTunes.
- **Perfil Automático de VRAM**:
  - `neural_rag_engine.py` ejecuta `E5` + `bge-reranker-v2-m3` en **CPU** automáticamente cuando la GPU tiene `< 16 GB` de VRAM (`SONIC_ANIMA_RAG_DEVICE=auto|cpu|cuda`), reservando la VRAM para LM Studio.
  - `audio_llm_service.py` activa cuantización **4-bit NF4** automática cuando la GPU tiene `< 18 GB` de VRAM (`SONIC_ANIMA_AUDIO_LAB_QUANT=auto|4bit|fp16`).

---

## Puesta en Marcha (Windows)

### Requisitos
- **Windows 10 / 11** (64 bits)
- **Python 3.10+** (recomendado: 3.11)
- **Node.js 20+** (recomendado: 22 LTS)
- **Opcional (recomendado para preset `DEEP` y Audio-LLM Lab)**: GPU NVIDIA con soporte CUDA (8 GB+ VRAM; 12 GB+ recomendado si comparte GPU con LM Studio)
- **Opcional (para análisis lírico, chatbot RAG y Asesor IA)**: **LM Studio** u **Ollama** sirviendo un endpoint OpenAI `/v1` local o en LAN

### 1. Clonar y Configurar `.env`

```powershell
git clone https://github.com/Stoetecc/sonic_anima.git
cd sonic_anima
copy .env.example .env
# Edita .env según tus integraciones (todas son opcionales)
```

Variables de entorno principales (consulta [`.env.example`](.env.example)):

| Variable | Uso | Valor por defecto |
|---|---|---|
| `SONIC_ANIMA_PUBLIC_URL` | URL HTTPS pública opcional para el menú de bandeja y CORS | `""` |
| `SONIC_ANIMA_CORS_ORIGINS` | Lista explícita de orígenes CORS separados por comas | localhost + LAN RFC1918 |
| `SONIC_ANIMA_EXTRA_LLM_ENDPOINTS` | Presets LAN extra (`Etiqueta=http://host:1234/v1,...`) | `""` |
| `SONIC_ANIMA_EXPORT_TOKEN` | Token Bearer para habilitar `/api/export/v1/*` | deshabilitado (`HTTP 503`) |
| `SONIC_ANIMA_RAG_DEVICE` | `auto`, `cpu` o `cuda` para E5 + Reranker | `auto` |
| `SONIC_ANIMA_AUDIO_LAB_QUANT` | `auto`, `4bit` o `fp16` para Audio-LLM Lab | `auto` |
| `PLEX_SERVER_URL` | URL por defecto de Plex Media Server | `http://127.0.0.1:32400` |
| `TRAZA_API_URL` / `TRAZA_API_TOKEN` | Integración opcional con Traza (scrobbles y features) | deshabilitado (`""`) |
| `LASTFM_API_KEY` | Clave API de Last.fm (también configurable desde la UI) | `""` |
| `MUSICBRAINZ_USER_AGENT` | User-Agent personalizado para MusicBrainz | `SonicAnima/1.0 (...)` |

### 2. Modo Desarrollo (`:5173` Vite HMR + `:8000` FastAPI)

Ejecuta **`start_app.bat`** (crea `backend\.venv`, instala dependencias, compila `SonicAnima.exe` si falta y levanta ambos servidores).

O de forma manual:

```powershell
# Backend
python -m venv backend\.venv
backend\.venv\Scripts\pip.exe install -r backend\requirements.txt
# Opcional CUDA: instala la rueda torch/torchaudio acorde a tu versión de CUDA

# Frontend
cd frontend
npm ci
npm run dev
```

### 3. Modo Producción (Bandeja del Sistema en `:8000`)

Compila el bundle web y el lanzador nativo de Windows (`SonicAnima.exe`, generado desde `Launcher.cs` usando el compilador `csc.exe` incluido en Windows con `/debug-`):

```powershell
build_frontend.bat
build_launcher.bat
```

Ejecuta **`SonicAnima.exe`** para servir la API y el frontend compilado en segundo plano en `http://127.0.0.1:8000` (y tu IP de LAN), con inicio automático opcional en Windows y watchdog. Ejecuta `permitir_acceso_red_local.bat` como Administrador para crear las reglas de firewall de red local.

> **Acceso HTTPS Privado (opcional):** Puedes publicar `:8000` con TLS mediante `tailscale serve --bg 8000` o detrás de Caddy/Nginx (en Caddy usa `flush_interval -1` para no retener el streaming SSE).

---

## API de Exportación Read-Only (`/api/export/v1/*`)

Consulta [`docs/export-api-v1.md`](docs/export-api-v1.md) para ver el contrato completo, paginación, sincronización incremental (`updated_since`) y autenticación Bearer.

---

## Verificación y Pruebas

Los tests de backend son scripts ejecutables directamente (exporta `PYTHONPATH=backend` si los lanzas desde un *worktree*):

```powershell
backend\.venv\Scripts\python.exe docs\map\check_links.py
backend\.venv\Scripts\python.exe backend\tests\test_core_infra.py
backend\.venv\Scripts\python.exe backend\tests\test_lyrics_system.py
backend\.venv\Scripts\python.exe backend\tests\test_recommendations.py
backend\.venv\Scripts\python.exe backend\tests\test_plex_integration.py
backend\.venv\Scripts\python.exe backend\tests\test_traza_integration.py
backend\.venv\Scripts\python.exe backend\tests\test_export_api.py
backend\.venv\Scripts\python.exe backend\tests\test_lmstudio_features.py
backend\.venv\Scripts\python.exe backend\tests\test_audio_lab.py
cd frontend; npm run build
```

---

## Documentación

- [`AGENTS.md`](AGENTS.md) — Invariantes arquitectónicos y guía para colaboradores
- [`docs/export-api-v1.md`](docs/export-api-v1.md) — Especificación de la API Read-Only v1
- [`docs/map/`](docs/map/effects.md) — Fichas de subsistemas (`effects`, `ipc-pipeline`, `rag-lyrics`, `discover-media`, `frontend-3d`)

## Licencia

Distribuido bajo la [Licencia MIT](LICENSE).
