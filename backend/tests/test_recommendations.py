"""Pruebas unitarias e integración para TASK-043: Motor Híbrido de Recomendaciones, Previews y Wishlist."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import AsyncMock, patch

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import CLAP_EMBEDDING_DIM, MERT_EMBEDDING_DIM
from database import get_db_connection, init_db
from services import new_releases_service as nr_mod
from services import preview_resolver_service as prev_mod
from services import recommendation_service as rec_mod


def _make_blob(dim: int, direction_idx: int) -> bytes:
    vec = np.zeros(dim, dtype=np.float32)
    vec[direction_idx % dim] = 1.0
    vec[(direction_idx + 1) % dim] = 0.35
    return vec.tobytes()


def _seed_test_db(db_path: Path) -> None:
    init_db(db_path)
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.isoformat()
    old_iso = (now_utc - timedelta(days=500)).isoformat()

    mert_metal = _make_blob(MERT_EMBEDDING_DIM, 10)
    clap_metal = _make_blob(CLAP_EMBEDDING_DIM, 5)
    mert_other = _make_blob(MERT_EMBEDDING_DIM, 300)
    clap_other = _make_blob(CLAP_EMBEDDING_DIM, 150)

    with get_db_connection(db_path) as conn:
        tracks = [
            # 1: Pista semilla escuchada y 5★ de Opeth
            (
                r"M:\Music\Opeth\Blackwater Park\01 - The Leper Affinity.flac",
                "01 - The Leper Affinity.flac",
                "The Leper Affinity",
                "Opeth",
                "Blackwater Park",
                "Progressive Metal",
                2001,
                25,
                now_iso,
                5.0,
                10,
                "COMPLETED",
                json.dumps({"duration_sec": 623.0, "bpm": 122.0}),
                mert_metal,
                clap_metal,
                now_iso,
            ),
            # 2..4: Álbum pendiente de Opeth con sufijo Remaster (0 escuchas)
            (
                r"M:\Music\Opeth\Morningrise\01 - Advent.flac",
                "01 - Advent.flac",
                "Advent",
                "Opeth",
                "Morningrise (2023 Abbey Road Remaster)",
                "Progressive Metal",
                1996,
                0,
                None,
                0.0,
                0,
                "COMPLETED",
                json.dumps({"duration_sec": 825.0, "bpm": 118.0}),
                mert_metal,
                clap_metal,
                now_iso,
            ),
            (
                r"M:\Music\Opeth\Morningrise\02 - The Night and the Silent Water.flac",
                "02 - The Night and the Silent Water.flac",
                "The Night and the Silent Water",
                "Opeth",
                "Morningrise (2023 Abbey Road Remaster)",
                "Progressive Metal",
                1996,
                0,
                None,
                0.0,
                0,
                "COMPLETED",
                json.dumps({"duration_sec": 660.0, "bpm": 115.0}),
                mert_metal,
                clap_metal,
                now_iso,
            ),
            (
                r"M:\Music\Opeth\Morningrise\03 - Nectar.flac",
                "03 - Nectar.flac",
                "Nectar",
                "Opeth",
                "Morningrise (2023 Abbey Road Remaster)",
                "Progressive Metal",
                1996,
                0,
                None,
                0.0,
                0,
                "COMPLETED",
                json.dumps({"duration_sec": 609.0, "bpm": 130.0}),
                mert_metal,
                clap_metal,
                now_iso,
            ),
            # 5: Artista 100% sin estrenar en librería pero similar en Last.fm + acústicamente cercano
            (
                r"M:\Music\Katatonia\Brave Murder Day\01 - Brave.flac",
                "01 - Brave.flac",
                "Brave",
                "Katatonia",
                "Brave Murder Day",
                "Doom Metal",
                1996,
                0,
                None,
                0.0,
                0,
                "COMPLETED",
                json.dumps({"duration_sec": 616.0, "bpm": 110.0}),
                mert_metal,
                clap_metal,
                now_iso,
            ),
            # 6: Joya olvidada (4.5★ y escuchada hace >500 días)
            (
                r"M:\Music\Northlane\Discoveries\01 - Dispossession.flac",
                "01 - Dispossession.flac",
                "Dispossession",
                "Northlane",
                "Discoveries",
                "Metalcore",
                2011,
                14,
                old_iso,
                4.5,
                6,
                "COMPLETED",
                json.dumps({"duration_sec": 223.0, "bpm": 140.0}),
                mert_metal,
                clap_metal,
                now_iso,
            ),
            # 7: Basura genérica que NO debe recomendarse como artista
            (
                r"M:\Music\Misc\track01.mp3",
                "track01.mp3",
                "Track 01",
                "Unknown Artist",
                "Musica",
                "Unknown",
                None,
                0,
                None,
                0.0,
                0,
                "COMPLETED",
                json.dumps({"duration_sec": 200.0, "bpm": 120.0}),
                mert_other,
                clap_other,
                now_iso,
            ),
        ]

        conn.executemany(
            """
            INSERT INTO tracks (
                file_path, file_name, title, artist, album, genre, year,
                user_play_count, last_played_at, user_rating, plex_view_count,
                status, scalar_metrics_json, mert_embedding_blob, deep_embedding_blob, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            tracks,
        )

        # Insertar scrobbles recientes de Opeth y Northlane
        now_ep = int(time.time())
        conn.executemany(
            """
            INSERT INTO user_scrobbles (track_id, artist, track_title, album, timestamp_epoch, timestamp_iso, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            [
                (1, "Opeth", "The Leper Affinity", "Blackwater Park", now_ep - 3600, now_iso, now_iso),
                (1, "Opeth", "The Leper Affinity", "Blackwater Park", now_ep - 7200, now_iso, now_iso),
                (6, "Northlane", "Dispossession", "Discoveries", now_ep - 86400 * 500, old_iso, now_iso),
            ],
        )

        # Poblar grafo Last.fm: Katatonia (local sin estrenar) y Mental Cruelty (externo)
        conn.executemany(
            """
            INSERT INTO lastfm_similar_artists (
                seed_artist_norm, seed_artist, similar_artist_norm, similar_artist, match_score, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?);
            """,
            [
                ("opeth", "Opeth", "katatonia", "Katatonia", 0.92, now_iso),
                ("opeth", "Opeth", "mental cruelty", "Mental Cruelty", 0.85, now_iso),
            ],
        )

        # Top releases: Morningrise (sí está local como Remaster) y Singularity de Northlane (NO está local)
        conn.executemany(
            """
            INSERT INTO lastfm_artist_top_releases (
                artist_norm, artist_name, album_norm, album_name, playcount, rank, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            [
                ("opeth", "Opeth", "morningrise", "Morningrise", 500000, 2, now_iso),
                ("opeth", "Opeth", "watershed", "Watershed", 750000, 1, now_iso),
                ("northlane", "Northlane", "singularity", "Singularity", 420000, 1, now_iso),
            ],
        )
        conn.commit()


def run_all_tests() -> None:
    # 1. Caducidad de URLs firmadas CDN
    expired_url = f"https://cdns-preview.dzcdn.net/stream/abc.mp3?hdnea=exp={int(time.time()) - 10}~acl=/*"
    valid_url = f"https://cdns-preview.dzcdn.net/stream/abc.mp3?hdnea=exp={int(time.time()) + 3600}~acl=/*"
    assert prev_mod._is_preview_url_expired(expired_url) is True
    assert prev_mod._is_preview_url_expired(valid_url) is False
    print("[OK] Detección de expiración de URLs firmadas de preview (Deezer CDN).")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        test_db = tmp_path / "test_rec.db"
        test_npz = tmp_path / "test_acoustic.npz"
        _seed_test_db(test_db)

        with (
            patch.object(rec_mod, "DB_PATH", test_db),
            patch.object(rec_mod, "ACOUSTIC_CACHE_FILE", test_npz),
            patch.object(prev_mod, "DB_PATH", test_db),
            patch.object(nr_mod, "DB_PATH", test_db),
        ):
            rec_mod.invalidate_recommendations_caches(include_acoustic=True)

            # 2. Recomendaciones locales
            local_res = rec_mod.compute_recommendations(
                scope="local",
                category="all",
                seed_window="all",
                social_weight=0.6,
                limit=50,
            )
            assert local_res["graph_synced"] is True
            artists_found = {
                it["artist"] for it in local_res["items"] if it["entity_type"] == "artist"
            }
            assert "Katatonia" in artists_found, f"Falta Katatonia en {artists_found}"
            assert "Unknown Artist" not in artists_found, "No debe recomendarse Unknown Artist"

            albums_found = {
                it["album"] for it in local_res["items"] if it["entity_type"] == "album"
            }
            assert "Morningrise (2023 Abbey Road Remaster)" in albums_found

            forgotten_res = rec_mod.compute_recommendations(
                scope="local",
                category="forgotten",
                forgotten_days=365,
            )
            forgotten_titles = {it["title"] for it in forgotten_res["items"]}
            assert "Dispossession" in forgotten_titles
            assert "Advent" not in forgotten_titles
            assert "Brave" not in forgotten_titles
            for it in forgotten_res["items"]:
                assert it["user_play_count"] > 0 or it["plex_view_count"] > 0
                assert "al 0%" not in it["reason_primary"]
            print("[OK] Motor híbrido local (Artistas vírgenes, Álbumes pendientes, Joyas olvidadas y filtro genérico).")

            # 3. Descubrimiento externo (Morningrise NO debe salir como externo; Watershed y Mental Cruelty SÍ)
            ext_res = rec_mod.compute_recommendations(
                scope="external",
                category="all",
                seed_window="all",
            )
            ext_artists = {
                it["artist"] for it in ext_res["items"] if it["entity_type"] == "artist"
            }
            ext_albums = {
                it["album"] for it in ext_res["items"] if it["entity_type"] == "album"
            }
            assert "Mental Cruelty" in ext_artists
            assert "Katatonia" not in ext_artists
            assert "Watershed" in ext_albums
            assert "Morningrise" not in ext_albums, "Morningrise ya existe como edición Remaster local"
            print("[OK] Cruce externo sin falsos positivos en ediciones Remaster.")

            # 3b. Filtrado avanzado de falsos álbumes externos (singles en disco, cobertura tracklist y scrobbles)
            now_iso_ext = datetime.now(timezone.utc).isoformat()
            now_ep_ext = int(time.time())
            with get_db_connection(test_db) as conn:
                conn.executemany(
                    """
                    INSERT INTO lastfm_artist_top_releases (
                        artist_norm, artist_name, album_norm, album_name, playcount, rank, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        ("opeth", "Opeth", "the leper affinity", "The Leper Affinity", 300000, 3, now_iso_ext),
                        ("opeth", "Opeth", "essential opeth", "Essential Opeth", 250000, 4, now_iso_ext),
                        ("opeth", "Opeth", "ghost reveries", "Ghost Reveries", 200000, 5, now_iso_ext),
                        ("northlane", "Northlane", "dispossession", "Dispossession", 180000, 2, now_iso_ext),
                    ],
                )
                conn.executemany(
                    """
                    INSERT INTO external_preview_cache (
                        cache_key, entity_type, artist, title, album, tracklist_json, fetched_at
                    ) VALUES (?, 'album', ?, ?, ?, ?, ?);
                    """,
                    [
                        # Álbum completo de 5 pistas donde solo el title-track está en disco (20% < 70%) -> NO debe ocultarse
                        (
                            "album::opeth::the leper affinity",
                            "Opeth",
                            "The Leper Affinity",
                            "The Leper Affinity",
                            json.dumps(
                                [
                                    {"title": "The Leper Affinity", "artist": "Opeth"},
                                    {"title": "Bleak", "artist": "Opeth"},
                                    {"title": "Harvest", "artist": "Opeth"},
                                    {"title": "The Drapery Falls", "artist": "Opeth"},
                                    {"title": "Dirge for November", "artist": "Opeth"},
                                ]
                            ),
                            now_iso_ext,
                        ),
                        # Recopilatorio de 4 pistas con 3 ya en librería (75% >= 70%) -> SÍ debe ocultarse
                        (
                            "album::opeth::essential opeth",
                            "Opeth",
                            "Essential Opeth",
                            "Essential Opeth",
                            json.dumps(
                                [
                                    {"title": "The Leper Affinity", "artist": "Opeth"},
                                    {"title": "Advent", "artist": "Opeth"},
                                    {"title": "Nectar", "artist": "Opeth"},
                                    {"title": "Windowpane", "artist": "Opeth"},
                                ]
                            ),
                            now_iso_ext,
                        ),
                    ],
                )
                # Álbum ya escuchado en user_scrobbles aunque no esté en disco -> SÍ debe ocultarse
                conn.execute(
                    """
                    INSERT INTO user_scrobbles (
                        track_id, artist, track_title, album, timestamp_epoch, timestamp_iso, created_at
                    ) VALUES (NULL, 'Opeth', 'Ghost of Perdition', 'Ghost Reveries', ?, ?, ?);
                    """,
                    (now_ep_ext - 1800, now_iso_ext, now_iso_ext),
                )
                conn.commit()

            ext_albums_adv = {
                it["album"]
                for it in rec_mod.compute_recommendations(
                    scope="external",
                    category="albums",
                    seed_window="all",
                    limit=50,
                )["items"]
            }
            assert "Watershed" in ext_albums_adv
            assert "Singularity" in ext_albums_adv
            assert "The Leper Affinity" in ext_albums_adv, "Álbum completo con <70% en disco no debe ocultarse por su title-track"
            assert "Essential Opeth" not in ext_albums_adv, "Recopilatorio con >=70% de pistas en librería debe ocultarse"
            assert "Ghost Reveries" not in ext_albums_adv, "Álbum ya presente en user_scrobbles debe ocultarse"
            assert "Dispossession" not in ext_albums_adv, "Single sin cachear cuya pista ya está en disco debe ocultarse"
            print("[OK] Filtrado de singles locales, cobertura de tracklist y álbumes ya scrobbleados.")

            # 4. Wishlist + auto-reconciliación cuando el álbum llega a la librería
            rec_mod.set_recommendation_feedback(
                entity_type="album",
                status="wishlist",
                artist="Opeth",
                album="Watershed",
                reason_summary="Top #1 de Opeth en Last.fm",
            )
            wish_before = rec_mod.list_wishlist_items()
            assert wish_before["wishlist_count"] == 1
            assert wish_before["acquired_count"] == 0

            # Simular que el usuario añade Watershed a su carpeta y SQLite lo indexa
            now_iso = datetime.now(timezone.utc).isoformat()
            with get_db_connection(test_db) as conn:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        file_path, file_name, title, artist, album, status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'COMPLETED', ?);
                    """,
                    (
                        r"M:\Music\Opeth\Watershed\01 - Coil.flac",
                        "01 - Coil.flac",
                        "Coil",
                        "Opeth",
                        "Watershed (Special Edition)",
                        now_iso,
                    ),
                )
                conn.commit()

            rec_mod.invalidate_recommendations_caches()
            wish_after = rec_mod.list_wishlist_items()
            assert wish_after["newly_reconciled"] == 1
            assert wish_after["wishlist_count"] == 0
            assert wish_after["acquired_count"] == 1
            assert wish_after["items"][0]["status"] == "acquired"
            print("[OK] Wishlist y auto-reconciliación automática tras ingesta de archivos nuevos.")

            # 5. Exportación M3U8 y resolución de preview con mock HTTP
            m3u_text = rec_mod.build_recommendations_m3u8([2, 5])
            assert m3u_text.startswith("#EXTM3U\n")
            assert "Opeth - Advent" in m3u_text
            assert r"M:\Music\Katatonia\Brave Murder Day\01 - Brave.flac" in m3u_text

            with patch.object(
                prev_mod.preview_resolver_service,
                "_get_json",
                new=AsyncMock(
                    return_value={
                        "data": [
                            {
                                "title": "Symphony of a Dying Star",
                                "duration": 270,
                                "preview": valid_url,
                                "link": "https://www.deezer.com/track/123",
                                "artist": {"name": "Mental Cruelty"},
                                "album": {
                                    "title": "Zwielicht",
                                    "cover_big": "https://cdn.example.com/cover.jpg",
                                },
                            }
                        ]
                    }
                ),
            ):
                prev_res = asyncio.run(
                    prev_mod.preview_resolver_service.resolve_preview(
                        entity_type="track",
                        artist="Mental Cruelty",
                        title="Symphony of a Dying Star",
                    )
                )
                assert prev_res["preview_url"] == valid_url
                assert prev_res["cover_url"] == "https://cdn.example.com/cover.jpg"
                assert "bandcamp" in prev_res["external_links"]
                assert "qobuz_store" in prev_res["external_links"]
                assert "deezer" in prev_res["external_links"]
                assert "spotify" not in prev_res["external_links"]

            direct_links = prev_mod.build_external_music_links(artist="Opeth", title="Advent")
            assert "deezer" in direct_links
            assert "spotify" not in direct_links

            # 6. Detalle local de pista individual (por track_id y por emparejamiento artista+título)
            track_detail_by_id = asyncio.run(
                rec_mod.get_recommendation_entity_detail(
                    scope="local",
                    entity_type="track",
                    artist="Opeth",
                    title="Advent",
                    album="Morningrise",
                    track_id=2,
                )
            )
            assert track_detail_by_id["entity_type"] == "track"
            assert len(track_detail_by_id["tracks"]) == 1
            assert track_detail_by_id["tracks"][0]["local_track_id"] == 2
            assert track_detail_by_id["tracks"][0]["title"] == "Advent"
            assert "deezer" in track_detail_by_id["external_links"]
            assert "spotify" not in track_detail_by_id["external_links"]

            track_detail_by_name = asyncio.run(
                rec_mod.get_recommendation_entity_detail(
                    scope="local",
                    entity_type="track",
                    artist="Opeth",
                    title="Advent",
                )
            )
            assert track_detail_by_name["entity_type"] == "track"
            assert len(track_detail_by_name["tracks"]) == 1
            assert track_detail_by_name["tracks"][0]["local_track_id"] == 2
            print("[OK] Exportación M3U8, previews 30s con Deezer (sin Spotify) y detalle local de pista.")

            # 7. New Releases (Out Now & Coming Soon, origen scrobbled vs similar y cruce con librería)
            today_d = datetime.now().date()
            five_days_ago = (today_d - timedelta(days=5)).isoformat()
            ten_days_ago = (today_d - timedelta(days=10)).isoformat()
            seven_days_ahead = (today_d + timedelta(days=7)).isoformat()
            now_iso_nr = datetime.now(timezone.utc).isoformat()

            # Verificar purga única v1 -> v2 de caché de New Releases
            with get_db_connection(test_db) as conn:
                conn.execute(
                    """
                    INSERT INTO artist_recent_releases (
                        artist_norm, artist_name, release_norm, release_title,
                        release_date, record_type, fetched_at
                    ) VALUES ('bleed', 'Bleed', 'stale', 'Stale v1 Release', ?, 'single', ?);
                    """,
                    (five_days_ago, now_iso_nr),
                )
                conn.commit()
            nr_mod._ensure_disambig_cache_v2()
            with get_db_connection(test_db) as conn:
                stale_cnt = conn.execute("SELECT COUNT(*) FROM artist_recent_releases;").fetchone()[0]
                assert stale_cnt == 0, "La migración de caché v2 debe purgar lanzamientos v1 obsoletos"

            with get_db_connection(test_db) as conn:
                conn.executemany(
                    """
                    INSERT INTO artist_recent_releases (
                        artist_norm, artist_name, release_norm, release_title,
                        release_date, record_type, cover_url, preview_url,
                        track_count, fans, source, external_url, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        # Álbum reciente de Opeth (artista escuchado por el usuario, ausente en librería)
                        (
                            "opeth",
                            "Opeth",
                            "the last will and testament",
                            "The Last Will and Testament",
                            five_days_ago,
                            "album",
                            "https://cdn.example.com/opeth_tlwat.jpg",
                            "",
                            8,
                            12000,
                            "deezer+itunes",
                            "https://www.deezer.com/album/999",
                            now_iso_nr,
                        ),
                        # Single reciente de Mental Cruelty (artista similar en Last.fm a Opeth)
                        (
                            "mental cruelty",
                            "Mental Cruelty",
                            "obsessis a daemonio",
                            "Obsessis a Daemonio - Single",
                            ten_days_ago,
                            "single",
                            "https://cdn.example.com/mc_single.jpg",
                            "",
                            1,
                            3500,
                            "itunes",
                            "",
                            now_iso_nr,
                        ),
                        # Álbum ya presente en la librería local (Watershed insertado arriba)
                        (
                            "opeth",
                            "Opeth",
                            "watershed",
                            "Watershed",
                            ten_days_ago,
                            "album",
                            "",
                            "",
                            7,
                            9000,
                            "deezer",
                            "",
                            now_iso_nr,
                        ),
                        # Lanzamiento futuro ("Coming Soon") de Mental Cruelty
                        (
                            "mental cruelty",
                            "Mental Cruelty",
                            "inferno",
                            "Inferno",
                            seven_days_ahead,
                            "album",
                            "https://cdn.example.com/mc_inferno.jpg",
                            "",
                            10,
                            0,
                            "itunes",
                            "",
                            now_iso_nr,
                        ),
                    ],
                )
                conn.commit()

            nr_out = nr_mod.compute_new_releases(
                release_tab="out_now",
                source_filter="all",
                record_types="all",
                recency_days=90,
                seed_window="all",
            )
            assert nr_out["out_now_count"] == 3
            assert nr_out["coming_soon_count"] == 1
            assert len(nr_out["coming_soon_preview"]) == 1
            assert nr_out["coming_soon_preview"][0]["album"] == "Inferno"

            by_album = {it["album"]: it for it in nr_out["items"]}
            assert "The Last Will and Testament" in by_album
            assert by_album["The Last Will and Testament"]["origin"] == "scrobbled"
            assert "Has escuchado a Opeth antes" in by_album["The Last Will and Testament"]["reason_primary"]
            assert by_album["The Last Will and Testament"]["in_library"] is False

            assert "Obsessis a Daemonio - Single" in by_album
            assert by_album["Obsessis a Daemonio - Single"]["origin"] == "similar"
            assert "Similar a Opeth" in by_album["Obsessis a Daemonio - Single"]["reason_primary"]
            assert by_album["Obsessis a Daemonio - Single"]["entity_type"] == "track"

            assert by_album["Watershed"]["in_library"] is True
            assert by_album["Watershed"]["scope"] == "local"

            # Filtro hide_in_library + solo álbumes
            nr_filtered = nr_mod.compute_new_releases(
                release_tab="out_now",
                source_filter="all",
                record_types="albums",
                hide_in_library=True,
                seed_window="all",
            )
            assert [it["album"] for it in nr_filtered["items"]] == ["The Last Will and Testament"]

            # Pestaña Coming Soon
            nr_upcoming = nr_mod.compute_new_releases(
                release_tab="coming_soon",
                seed_window="all",
            )
            assert len(nr_upcoming["items"]) == 1
            assert nr_upcoming["items"][0]["album"] == "Inferno"
            assert nr_upcoming["items"][0]["release_status"] == "coming_soon"
            print("[OK] Motor New Releases (Out Now, Coming Soon, motivos Last.fm y cruce con librería local).")

            # 8. Desambiguación de homónimos (ej. perfil contaminado de "Bleed" en Deezer vs iTunes verificado por ancla)
            orch = nr_mod.NewReleasesSyncOrchestrator()
            bleed_cand = {
                "artist_norm": "bleed",
                "artist_name": "Bleed",
                "anchor_tracks": ["Silver", "Enervation"],
                "anchor_albums": ["Somebody's Closer"],
                "expected_genres": ["Rock", "Alternative"],
            }
            polluted_dz = [
                {
                    "artist_name": "Bleed",
                    "release_title": title_s,
                    "release_date": five_days_ago,
                    "record_type": "single",
                    "cover_url": f"https://cdn.example.com/dz_{idx}.jpg",
                    "track_count": 0,
                    "fans": 0,
                    "source": "deezer",
                    "external_url": f"https://www.deezer.com/album/{1000 + idx}",
                }
                for idx, title_s in enumerate(
                    [
                        "ke vamos hacer amor?",
                        "TT LA MIA LIFE",
                        "stuck in the 90's",
                        "Deux",
                        "Valentine",
                        "Molly!",
                        "adhd",
                        "against me",
                    ]
                )
            ]

            with (
                patch.object(orch, "_fetch_artist_releases_deezer", new=AsyncMock(return_value=(polluted_dz, True))),
                patch.object(orch, "_fetch_artist_releases_itunes", new=AsyncMock(return_value=([], True, True))),
            ):
                scanned_bleed = asyncio.run(orch._scan_single_artist(None, bleed_cand, ten_days_ago))  # type: ignore[arg-type]
                assert scanned_bleed == [], f"No debe aceptar singles contaminados de homónimos: {scanned_bleed}"

            # Corroboración cruzada: si el lanzamiento legítimo sí está en iTunes, se fusiona como deezer+itunes y filtra el resto
            legit_dz = polluted_dz + [
                {
                    "artist_name": "Bleed",
                    "release_title": "Bleed (Audiotree Live)",
                    "release_date": five_days_ago,
                    "record_type": "ep",
                    "cover_url": "https://cdn.example.com/dz_legit.jpg",
                    "track_count": 0,
                    "fans": 500,
                    "source": "deezer",
                    "external_url": "https://www.deezer.com/album/777",
                }
            ]
            legit_it = [
                {
                    "artist_name": "Bleed",
                    "release_title": "Bleed (Audiotree Live) - EP",
                    "release_date": five_days_ago,
                    "record_type": "ep",
                    "cover_url": "https://cdn.example.com/it_legit.jpg",
                    "track_count": 5,
                    "fans": 0,
                    "source": "itunes",
                    "external_url": "https://music.apple.com/album/777",
                }
            ]
            with (
                patch.object(orch, "_fetch_artist_releases_deezer", new=AsyncMock(return_value=(legit_dz, True))),
                patch.object(orch, "_fetch_artist_releases_itunes", new=AsyncMock(return_value=(legit_it, True, True))),
            ):
                scanned_corroborated = asyncio.run(orch._scan_single_artist(None, bleed_cand, ten_days_ago))  # type: ignore[arg-type]
                assert len(scanned_corroborated) == 1
                assert scanned_corroborated[0]["release_title"] == "Bleed (Audiotree Live)"
                assert scanned_corroborated[0]["source"] == "deezer+itunes"
                assert scanned_corroborated[0]["track_count"] == 5

            print("[OK] Desambiguación estricta de homónimos y filtrado de perfiles Deezer contaminados.")

    print("\nTODAS LAS PRUEBAS DE RECOMENDACIONES PASARON EXITOSAMENTE.")


if __name__ == "__main__":
    run_all_tests()
