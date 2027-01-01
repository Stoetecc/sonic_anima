# Sonic Anima

**Rediscover the music you already own.**

> **Languages:** [English](README.md) · [Leer en español](README.es.md) · **License:** [MIT](LICENSE)

If you have thousands of songs sitting on a hard drive or a NAS, chances are you only ever play a small handful of them. Sonic Anima is an app you run on your own computer that "listens" to your entire collection — how every track sounds and what its lyrics are about — and turns that into fun, useful ways to enjoy it again:

- 💬 **Talk to your library.** Ask things like *"sad songs about leaving home"* or *"something like this album, but calmer"*, and an AI assistant answers using the songs you actually have.
- 🌌 **Explore your music as a 3D galaxy.** Every song is a star, and songs that sound alike sit close together, so you can wander around and stumble upon forgotten corners of your collection.
- 💎 **Find forgotten gems and new favourites.** Get suggestions from your own shelves that you haven't played in years, plus new artists and releases you'll probably love, with 30-second previews and links to buy them in lossless quality.
- 📖 **Understand your albums.** Read what each song and concept album is really about, browse your library by themes (love, loss, rebellion…) and genres.
- 🎛️ **Play DJ and tidy up.** Build smooth transitions between any two songs, or detect duplicates and alternate versions without touching your files.

**Private by design:** everything runs locally. Your music files, listening history and AI models stay on your machine; online services such as Last.fm, Plex or MusicBrainz are entirely optional.

**Who is it for?** Music lovers with a big local library (`FLAC`, `WAV`, `MP3`; tested with ~30,000 tracks) who want more than a regular player. It works best on a Windows PC with an NVIDIA GPU and a local LLM server ([LM Studio](https://lmstudio.ai/) or [Ollama](https://ollama.com/)).

<details>
<summary><b>Under the hood</b></summary>

Sonic Anima is a self-hosted, local-first **AI Music Curation, Tri-Modal RAG & 3D Acoustic Constellation** platform: FastAPI + an isolated GPU compute worker, SQLite (WAL + FTS5), MERT / LAION-CLAP audio embeddings, multilingual E5 lyric embeddings with a reranker, UMAP + HDBSCAN, and a React + Three.js (GLSL) frontend. The full technical breakdown follows below.

</details>

---

## Features by Module

1. **Lyrics, Semantic Themes & Tri-Modal RAG Agent (`LyricsTab`)**:
   - Captures synced/plain lyrics from `.lrc` / `.txt` sidecars, embedded tags, and **LRCLIB**.
   - Local LLM semantic analysis per track and full **conceptual album narrative arcs** (using **LM Studio** or **Ollama** OpenAI-compatible `/v1` endpoints, with automatic `<think>` stripping and zero silent heuristic fallbacks).
   - **16 canonical macro-themes** with hierarchical sub-theme clustering and canonical macro-genre filtering.
   - **Agentic Tri-Modal RAG Chatbot** combining `intfloat/multilingual-e5-base` (768D), centered `LAION-CLAP` acoustic vectors (512D), `BAAI/bge-reranker-v2-m3`, SQLite **FTS5 BM25**, tool-calling (with automatic XML `<tool_call>` fallback), and clean SSE streaming.
2. **Hybrid Discovery, New Releases & Wishlist (`DiscoverTab`)**:
   - *In your library* & *Forgotten Gems* combining Last.fm collaborative graph, MERT/CLAP acoustic taste vectors, Last.fm scrobble counts, and independent Plex star ratings.
   - *Outside your library* discovery with official 30s **Deezer / iTunes** previews (no DRM bypass), external covers, rich entity drawers, and direct lossless store links (Bandcamp, Qobuz, 7digital, HDtracks).
   - *New Releases Radar* (*Out Now* & *Coming Soon*) automatically flagging releases you already own on disk.
   - *Wishlist* with automatic reconciliation on library rescans and `.m3u8` export.
   - On-demand **AI Advisor** briefings and personalized recommendations via your local LLM.
3. **3D Constellations Explorer (`VisualizerTab`)**:
   - Custom **Three.js / WebGL** GLSL shader point cloud rendering ~30,000 tracks in a single draw call.
   - Two spatial modes: `umap` over `ultra_hybrid` features (`MERT-v1-330M` 1024D + `LAION-CLAP` 512D + DSP) with `robust` scaling & **HDBSCAN** clustering, or explicit `manual` acoustic axes.
   - **5 color lenses**: `constellations`, `fourth_dimension`, `macro_genre`, `lyric_theme`, and `listening_heatmap`.
   - Side inspector with HTTP 206 streaming player, waveform preview, and one-click jump to the RAG chatbot.
4. **Experiments & Audio-LLM Lab (`ExperimentsTab`)**:
   - *Sonic Bridge (A → B)*: builds smooth acoustic + harmonic (BPM/Camelot) + lyrical transition paths between any two tracks.
   - *Instrumentation & Mix Audit (`AudioLabTab`)*: on-demand GPU Audio-LLM inspection (`Qwen2-Audio-7B-Instruct`, `MOSS-Music-8B`, or DSP hybrid mode) with explicit VRAM load/unload controls.
   - *Duplicate & Alternate Version Detector*: read-only acoustic audit for transcodes, live versions, remixes, and sonic twins.
5. **Master Pipeline & AI Genre Taxonomy (`AnalysisTab`)**:
   - Orchestrated **2-process architecture** (`FastAPI Web` + isolated `Compute Worker` over a separate SQLite IPC bus) with `FAST` and `DEEP` presets, **Beat This!** beat/downbeat tracking, MusicBrainz/Last.fm enrichment, Last.fm/Plex/**Traza** sync, and hierarchical AI genre taxonomy.
   - Embedded **Read-Only Export API (`/api/export/v1/*`)** protected by constant-time Bearer auth (`SONIC_ANIMA_EXPORT_TOKEN`).
   - Built-in **local-only embedded artwork cache** (SHA-1 deduplicated compact WebP previews, keeping local art strictly isolated from external catalog covers).

---

## Architecture

```mermaid
flowchart LR
  UI["React 18 + TypeScript + Three.js (GLSL)"] <-->|"HTTP / SSE (no GZip on /stream)"| API["FastAPI Web Server (:8000)"]
  API <-->|"SQLite IPC (ipc_bus.db)"| WRK["Compute Worker (BELOW_NORMAL / P-Cores)"]
  API <-->|"WAL Read/Write"| DB[("SQLite (music_library.db + FTS5)")]
  WRK <-->|"DSP / MERT / CLAP / Beat This! / UMAP"| DB
  API <-->|"OpenAI /v1 + SSE"| LLM["Local LLM (LM Studio / Ollama)"]
  API <-->|"Optional Sync"| EXT["Traza / Last.fm / Plex / LRCLIB / MB / Deezer / iTunes"]
  RO["External RO Consumers"] -->|"Bearer Token / ?mode=ro"| API
```

### Technical Highlights
- **Strict Dual-Database Isolation**: `ipc_bus.db` decouples worker commands/telemetry from `music_library.db` to prevent SQLite WAL contention during heavy DSP/GPU batches.
- **File-Identity Resilience**: tracks use a 128-bit BLAKE2b `partial_hash` (first/last 64 KB + size) to preserve ratings, scrobbles, lyrics, and embeddings across renames and folder moves.
- **Plex vs. Last.fm Separation**: star ratings (`0.0–5.0★`) and `plex_view_count` stay strictly independent from Last.fm scrobble counts (`user_play_count`).
- **Rate-Limited Public Integrations**: enforces 1 req/s on MusicBrainz, 0.25 s spacing on Last.fm, and dedicated limiters for Deezer/iTunes.
- **Hardware & Automatic VRAM Profile**:
  - `neural_rag_engine.py` automatically runs `E5` + `bge-reranker-v2-m3` on **CPU** when GPU VRAM `< 16 GB` (`SONIC_ANIMA_RAG_DEVICE=auto|cpu|cuda`), reserving full GPU memory for LM Studio.
  - `audio_llm_service.py` automatically enables **4-bit NF4 quantization** when GPU VRAM `< 18 GB` (`SONIC_ANIMA_AUDIO_LAB_QUANT=auto|4bit|fp16`).

---

## Getting Started (Windows)

### Prerequisites
- **Windows 10 / 11** (64-bit)
- **Python 3.10+** (recommended: 3.11)
- **Node.js 20+** (recommended: 22 LTS)
- **Optional (recommended for `DEEP` preset & Audio-LLM Lab)**: NVIDIA GPU with CUDA support (8 GB+ VRAM for embeddings; 12 GB+ recommended when running alongside LM Studio)
- **Optional (for lyrics analysis, RAG chatbot & AI Advisor)**: **LM Studio** or **Ollama** running an OpenAI-compatible `/v1` server locally or on your LAN

### 1. Clone & Configure Environment

```powershell
git clone https://github.com/Stoetecc/sonic_anima.git
cd sonic_anima
copy .env.example .env
# Edit .env as needed (all integrations are optional)
```

Key optional environment variables (see [`.env.example`](.env.example)):

| Variable | Purpose | Default |
|---|---|---|
| `SONIC_ANIMA_PUBLIC_URL` | Public HTTPS URL shown in tray menu and added to CORS | `""` |
| `SONIC_ANIMA_CORS_ORIGINS` | Comma-separated explicit CORS origins override | localhost + RFC1918 LAN |
| `SONIC_ANIMA_EXTRA_LLM_ENDPOINTS` | Extra LAN presets (`Label=http://host:1234/v1,...`) | `""` |
| `SONIC_ANIMA_EXPORT_TOKEN` | Bearer token enabling `/api/export/v1/*` RO API | disabled (`HTTP 503`) |
| `SONIC_ANIMA_RAG_DEVICE` | `auto`, `cpu`, or `cuda` for E5 + Reranker | `auto` |
| `SONIC_ANIMA_AUDIO_LAB_QUANT` | `auto`, `4bit`, or `fp16` for Audio-LLM Lab | `auto` |
| `PLEX_SERVER_URL` | Default Plex Media Server URL | `http://127.0.0.1:32400` |
| `TRAZA_API_URL` / `TRAZA_API_TOKEN` | Optional Traza scrobble/feature sync integration | disabled (`""`) |
| `LASTFM_API_KEY` | Optional Last.fm API key (also configurable via UI) | `""` |
| `MUSICBRAINZ_USER_AGENT` | Custom MusicBrainz User-Agent | `SonicAnima/1.0 (...)` |

### 2. Development Mode (`:5173` Vite HMR + `:8000` FastAPI)

Run **`start_app.bat`** (automatically creates `backend\.venv`, installs Python dependencies, compiles `SonicAnima.exe` if missing, and launches both servers).

Or manually:

```powershell
# Backend
python -m venv backend\.venv
backend\.venv\Scripts\pip.exe install -r backend\requirements.txt
# Optional GPU CUDA PyTorch wheel: install torch/torchaudio matching your CUDA version

# Frontend
cd frontend
npm ci
npm run dev
```

### 3. Production Mode (System Tray Launcher on `:8000`)

Build both the production frontend bundle and the native Windows launcher (`SonicAnima.exe`, compiled cleanly from `Launcher.cs` via Windows' built-in `csc.exe` with `/debug-`):

```powershell
build_frontend.bat
build_launcher.bat
```

Then run **`SonicAnima.exe`** to serve both the API and compiled React SPA silently on `http://127.0.0.1:8000` (and your LAN IP), with optional Windows autostart and crash watchdog. Run `permitir_acceso_red_local.bat` as Administrator if you want firewall rules for LAN access.

> **Private HTTPS Access (optional):** You can expose `:8000` privately over TLS with `tailscale serve --bg 8000` or behind Caddy/Nginx (for Caddy, set `flush_interval -1` so SSE streaming stays unbuffered).

---

## Read-Only Export API (`/api/export/v1/*`)

See [`docs/export-api-v1.md`](docs/export-api-v1.md) for the full contract, pagination, incremental sync (`updated_since`), and Bearer token configuration.

---

## Verification & Testing

Backend tests are standalone executable scripts (run with `PYTHONPATH=backend` if executed from a worktree):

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

## Documentation

- [`AGENTS.md`](AGENTS.md) — Architecture invariants & contributor guide
- [`docs/export-api-v1.md`](docs/export-api-v1.md) — Read-Only Export API v1 specification
- [`docs/map/`](docs/map/effects.md) — Subsystem maps (`effects`, `ipc-pipeline`, `rag-lyrics`, `discover-media`, `frontend-3d`)

## License

Released under the [MIT License](LICENSE).
