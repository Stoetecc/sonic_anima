# API de Exportación Read-Only (`/api/export/v1/*`)

Contrato versionado, estable y estrictamente de **solo lectura** de Sonic Anima para consumidores externos.

- **Garantía Read-Only**: el repositorio (`backend/db/export_repo.py`) abre `music_library.db` exclusivamente en modo SQLite URI `?mode=ro` + `PRAGMA query_only=ON;`. Nunca escribe en la base de datos ni dispara inferencia LLM.
- **Desacoplamiento**: sus esquemas Pydantic viven en `backend/routers/export_models.py`, separados de `backend/models.py`.

---

## 1. URLs Base

- **Local por defecto**: `http://127.0.0.1:8000/api/export/v1`
- **LAN / Reverse Proxy HTTPS**: `https://<tu-dominio>/api/export/v1` (o `http://<ip-lan>:8000/api/export/v1`)

---

## 2. Autenticación y Configuración

Todas las rutas bajo `/api/export/v1/*` requieren un **Bearer token de solo lectura** configurado mediante la variable de entorno `SONIC_ANIMA_EXPORT_TOKEN`:

```http
Authorization: Bearer <SONIC_ANIMA_EXPORT_TOKEN>
```

- Validación en tiempo constante con `hmac.compare_digest`.
- **`HTTP 503 Service Unavailable`**: `SONIC_ANIMA_EXPORT_TOKEN` no está configurado o está vacío (exportación deshabilitada por seguridad).
- **`HTTP 401 Unauthorized`** (con `WWW-Authenticate: Bearer`): cabecera ausente, esquema distinto de `Bearer` o token inválido.
- **`HTTP 404 Not Found`**: pista o álbum analizado inexistente.

### Dónde configurar el token
`backend/config.py` carga automáticamente `<repo-root>/.env` y `backend/.env` al arrancar usando `os.environ.setdefault(...)` (las variables de entorno del sistema siempre tienen prioridad):

1. Generar un token seguro:
   ```powershell
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
2. Guardarlo en `.env` en la raíz del proyecto (ignorado por Git):
   ```dotenv
   SONIC_ANIMA_EXPORT_TOKEN=<token-generado>
   ```
3. Reiniciar Sonic Anima (`SonicAnima.exe` / `deploy_server.ps1 -SkipFrontend -SkipPull`) y guardar el **mismo** valor en la configuración de secretos del consumidor externo.

---

## 3. Endpoints

### `GET /api/export/v1/status`
Comprueba el estado de la API RO y devuelve conteos rápidos de disponibilidad (`completed_tracks`, `tracks_with_lyrics`, `tracks_llm_analyzed`, `albums_llm_analyzed`) junto a `api_version`, `export_enabled`, `read_only` y `fts5_available`.

### `GET /api/export/v1/tracks/search`
Búsqueda paginada FTS5 (letras/resúmenes) + metadatos normalizados (título/artista/álbum, tolerante a tildes).

**Parámetros query**:
- `q` (`str`, default `""`)
- `only_analyzed` (`bool`, default `false`)
- `macro_theme_id` (`int`, opcional)
- `language` (`str`, opcional, p. ej. `es`, `en`)
- `updated_since` (`str`, opcional, ISO-8601 sobre `llm_analyzed_at >=`)
- `limit` (`1..200`, default `50`)
- `offset` (`>=0`, default `0`)

**Campos por elemento (`items[]`)**: `id`, `partial_hash`, `title`, `artist`, `album`, `year`, `language`, `lyrics_status`, `llm_status`, `macro_theme`, `macro_theme_id`, `macro_theme_slug`, `macro_theme_color`, `sub_topics`, `summary`, `key_quote`, `lyrics_excerpt`, `llm_analyzed_at`.

### `GET /api/export/v1/tracks/{track_id}`
Detalle completo de letra, análisis LLM y perfil de álbum asociado.

**Parámetros query**:
- `include_album_story` (`bool`, default `false`): cuando es `true`, incluye `full_story` y `story_acts` dentro de `album_profile` en la misma llamada.

**Campos principales**: `id`, `track_id`, `partial_hash`, `title`, `artist`, `album`, `year`, `genre`, `macro_genre`, `clean_subgenres`, `duration_sec`, `is_instrumental`, `lyrics_status`, `language`, `plain_lyrics`, `synced_lrc`, `is_synced`, `lyric_line_count`, `source`, `fetched_at`, `llm_status`, `macro_theme`, `macro_theme_id`, `macro_theme_slug`, `macro_theme_color`, `sub_topics`, `clustered_topics[]`, `summary`, `emotional_tone`, `lyric_valence`, `poetic_density`, `key_quote`, `llm_model`, `llm_analyzed_at`, `album_profile`.

### `GET /api/export/v1/albums/search`
Búsqueda paginada de álbumes con perfil narrativo analizado (`llm_status = 'analyzed'`).

**Parámetros query**:
- `q` (`str`, default `""`)
- `macro_theme_id` (`int`, opcional; coincide con tema primario o secundario)
- `narrative_type` (`str`, opcional: `story_concept`, `thematic_cycle`, `collection`)
- `updated_since` (`str`, opcional, ISO-8601 sobre `llm_analyzed_at >=`)
- `limit` (`1..200`, default `50`)
- `offset` (`>=0`, default `0`)

**Campos por elemento (`items[]`)**: `id`, `artist_name`, `album_name`, `year`, `macro_theme`, `macro_theme_id`, `macro_theme_slug`, `macro_theme_color`, `secondary_macro_theme`, `secondary_macro_theme_id`, `sub_topics`, `narrative_type`, `concept_summary`, `dominant_tone`, `album_valence`, `cohesion_score`, `track_count`, `tracks_signature`, `llm_analyzed_at`.

### `GET /api/export/v1/albums/{album_id}`
Perfil narrativo completo de un álbum analizado más la lista ordenada de pistas (`tracks[]`).

**Campos principales**: `id`, `artist_name`, `album_name`, `year`, `genre`, `macro_genre`, `clean_subgenres`, `macro_theme`, `secondary_macro_theme`, `sub_topics`, `concept_summary`, `narrative_arc`, `narrative_type`, `full_story`, `story_acts[]`, `emotional_progression`, `recurring_motifs`, `dominant_tone`, `album_valence`, `cohesion_score`, `track_count`, `tracks_signature`, `llm_model`, `llm_analyzed_at`, y `tracks[]` con `track_id`, `partial_hash`, `title`, `artist`, `track_order`, `role_in_album`, `macro_theme`, `macro_theme_id`, `track_summary`, `key_quote`, `emotional_tone`, `language`, `llm_analyzed_at`.

---

## 4. Deduplicación y Re-sync Recomendados

- **Pistas**: usar `partial_hash` (BLAKE2b 128-bit estable entre entornos/renombrados) como clave externa de deduplicación; `llm_analyzed_at` permite detectar si la pista fue reanalizada desde la última importación.
- **Álbumes**: usar `tracks_signature` + `llm_analyzed_at` para detectar cambios en el tracklist o reanálisis narrativos.
- **Sincronización incremental**: pasar `updated_since=<último_llm_analyzed_at_importado>` en `/tracks/search` y `/albums/search`.
