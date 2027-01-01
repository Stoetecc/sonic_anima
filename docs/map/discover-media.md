---
status: verified
verified_at: 2026-12-06
commit: 9922e00
---
# Descubrimiento, Integraciones Externas y Carátulas

Mapa del motor híbrido de recomendaciones, radar de novedades, separación estricta Plex vs Last.fm y separación estricta de carátulas locales vs externas.

---

## 1. Subsistemas y Contratos

| Subsistema | Archivo y ancla | Fuente / Persistencia |
| :--- | :--- | :--- |
| **Motor de recomendaciones y Wishlist** | `backend/services/recommendation_service.py` (`compute_recommendations`, `:1887`; `LastFmGraphSyncOrchestrator`, `:794`; `reconcile_wishlist_with_library`, `:1518`; `build_recommendations_m3u8`, `:3052`) | Cruza grafo Last.fm + vectores de gusto acústico (`_AcousticTasteVectorStore`, `:134`, cacheado en `backend/.projection_cache/acoustic_taste_vectors_v2.npz`) + feedback/wishlist. |
| **Radar de Novedades** | `backend/services/new_releases_service.py` (`NewReleasesSyncOrchestrator`, `:517`; `compute_new_releases`, `:1135`) | Cruza perfil del usuario con catálogos públicos Deezer e iTunes (*Out Now* / *Coming Soon*), detectando si ya está en disco. |
| **Previews 30s y Portadas Externas** | `backend/services/preview_resolver_service.py` (`ExternalPreviewResolverService`, `:121`; `_is_preview_url_expired`, `:74`) | Tabla `external_preview_cache`. Solo APIs públicas oficiales (Deezer/iTunes, sin evasión DRM) + enlaces a tiendas lossless (`build_external_music_links`, `:39`). |
| **Carátulas Locales (Biblioteca)** | `backend/services/artwork_service.py` (`extract_and_cache_track_artwork`, `:298`; `get_track_artwork_response`, `:446`; `ArtworkPrecacheOrchestrator`, `:554`) | Tabla `track_artwork_cache` + blobs WebP (`sm` ≤ 128 px, `md` ≤ 320 px) deduplicados por SHA-1 en `backend/.artwork_cache/blobs/` (`:57`). |
| **Plex Ratings** | `backend/services/plex_rating_service.py` (`PlexRatingService`, `:169`; `_plex_rating_to_stars`, `:48`) | `user_plex_ratings` → `user_rating` (`0.0..5.0★`) y `plex_view_count`. |
| **Last.fm Scrobbles / Traza** | `backend/services/lastfm_scrobble_service.py` (`LastFmScrobbleService`, `:75`; `LastFmSyncOrchestrator`, `:235`), `backend/services/traza_sync_service.py` (`TrazaSyncService`, `:27`) | `user_scrobbles` → `user_play_count`; consume incrementalmente desde Traza (`/api/v1/music/*`) cuando está configurado y sube features IA. |

---

## 2. Límites Estrictos (Hits / Does Not Hit)

1. **Carátulas locales ≠ Portadas externas**:
   - `artwork_service.py` extrae **exclusivamente** arte incrustado en el fichero de audio (nunca `folder.jpg` ni internet). En cache hit nunca hace `os.stat` ni lecturas SMB, y nunca envenena la caché negativa si el NAS no responde.
   - `preview_resolver_service.py` sirve solo a candidatos externos y novedades de `DiscoverTab`, refrescando URLs CDN firmadas cuando expiran (`exp=...`).
2. **Plex ≠ Last.fm**:
   - Valoraciones por estrellas (`user_rating`) y reproducciones Plex (`plex_view_count`) son independientes de los scrobbles Last.fm (`user_play_count`).
3. **Invalidación de caché en Discover**:
   - Si modificas la biblioteca, feedback o embeddings acústicos, revisa `invalidate_recommendations_caches` (`backend/services/recommendation_service.py:626`).
4. **Rate limits**: respetar 1 req/s en MusicBrainz, 0.25 s en Last.fm y rate limiters de Deezer/iTunes.

- **Tests relevantes**: `backend/tests/test_recommendations.py`, `backend/tests/test_lastfm_window_sync.py`, `backend/tests/test_plex_integration.py`.
