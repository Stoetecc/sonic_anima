"""Pruebas unitarias e integración para TASK-039: Plex Media Server (1-5★) y eliminación de Loved Tracks."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import sys
import tempfile
from unittest.mock import AsyncMock, patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import (
    build_local_plex_matcher_index,
    fetch_all_completed_tracks,
    fetch_lastfm_overlay_map,
    fetch_track_by_id,
    get_db_connection,
    get_lastfm_overlay_signature,
    get_lastfm_summary,
    get_plex_summary,
    init_db,
    match_plex_track_in_index,
    normalize_plex_path,
    recalculate_and_relink_lastfm_stats,
    recalculate_and_relink_plex_stats,
    replace_plex_ratings_snapshot,
    save_lastfm_scrobbles_batch,
    save_track_lyrics_atomic,
    save_track_lyrics_llm_atomic,
)
from services import lastfm_scrobble_service as lfm_mod
from services.lyrics_llm_service import compute_lyric_embedding, query_lyrics_chatbot
from services.plex_rating_service import PlexRatingService


def _seed_tracks_for_plex(db_path: Path) -> None:
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_db_connection(db_path) as conn:
        rows = [
            (
                1,
                r"\\192.0.2.10\d\Music\ArtistA\AlbumA\01 - Starlight.flac",
                "01 - Starlight.flac",
                r"\\192.0.2.10\d\Music",
                "Starlight",
                "Muse",
                "Black Holes",
                "Alternative Rock",
                2006,
                "FLAC",
                '{"bpm": 122.0, "rms_energy_mean": 0.22, "spectral_centroid_mean": 2100.0}',
                "COMPLETED",
                "DEEP",
                3,
                now_iso,
                now_iso,
            ),
            (
                2,
                r"\\192.0.2.10\d\Music\ArtistB\AlbumB\02 - Lateralus.flac",
                "02 - Lateralus.flac",
                r"\\192.0.2.10\d\Music",
                "Lateralus",
                "Tool",
                "Lateralus",
                "Progressive Metal",
                2001,
                "FLAC",
                '{"bpm": 130.0, "rms_energy_mean": 0.19, "spectral_centroid_mean": 1950.0}',
                "COMPLETED",
                "DEEP",
                3,
                now_iso,
                now_iso,
            ),
            (
                3,
                r"\\192.0.2.10\d\Music\ArtistC\AlbumC\03 - Unrated Track.mp3",
                "03 - Unrated Track.mp3",
                r"\\192.0.2.10\d\Music",
                "Unrated Track",
                "Opeth",
                "Damnation",
                "Progressive Rock",
                2003,
                "MP3",
                '{"bpm": 88.0, "rms_energy_mean": 0.10, "spectral_centroid_mean": 1350.0}',
                "COMPLETED",
                "DEEP",
                3,
                now_iso,
                now_iso,
            ),
        ]
        conn.executemany(
            """
            INSERT INTO tracks (
                id, file_path, file_name, folder_root, title, artist, album, genre, year,
                format, scalar_metrics_json, status, preset_analyzed, preset_level, analyzed_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )
        conn.commit()


def test_schema_removes_loved_and_adds_plex_columns() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "legacy_upgrade.db"
        # Simular BD antigua con is_loved, idx_tracks_is_loved y tabla user_loved_tracks
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            """
            CREATE TABLE tracks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL UNIQUE,
                file_name TEXT NOT NULL,
                folder_root TEXT,
                is_loved INTEGER DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'PENDING',
                preset_analyzed TEXT NOT NULL DEFAULT 'NONE',
                preset_level INTEGER NOT NULL DEFAULT 0,
                analyzed_at TEXT,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute("CREATE INDEX idx_tracks_is_loved ON tracks(is_loved);")
        conn.execute("CREATE TABLE user_loved_tracks (id INTEGER PRIMARY KEY AUTOINCREMENT, artist TEXT);")
        conn.commit()
        conn.close()

        init_db(db_path)

        with get_db_connection(db_path) as check_conn:
            cols = {r["name"] for r in check_conn.execute("PRAGMA table_info(tracks);").fetchall()}
            assert "user_rating" in cols
            assert "plex_view_count" in cols
            assert "plex_last_viewed_at" in cols
            assert "is_loved" not in cols

            tables = {
                r["name"]
                for r in check_conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
            }
            assert "user_plex_ratings" in tables
            assert "user_loved_tracks" not in tables

        assert not hasattr(lfm_mod.LastFmScrobbleService, "fetch_loved_tracks_page")
        lfm_sum = get_lastfm_summary(db_path)
        assert "local_loved_count" not in lfm_sum
        assert "loved_tracks_total" not in lfm_sum


def test_plex_4_level_matcher_unc_drive_and_metadata() -> None:
    p_unc = normalize_plex_path(r"\\192.0.2.10\D\Music\ArtistA\AlbumA\01 - Starlight.flac")
    p_drv = normalize_plex_path(r"D:\Music\ArtistA\AlbumA\01 - Starlight.flac")
    assert p_unc["drive_equiv"] == p_drv["drive_equiv"] == "d:/music/artista/albuma/01 - starlight.flac"

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "matcher.db"
        _seed_tracks_for_plex(db_path)
        idx = build_local_plex_matcher_index(db_path)

        # Nivel 1: Traducción UNC <-> Unidad local
        tid1, m1 = match_plex_track_in_index(
            r"D:\Music\ArtistA\AlbumA\01 - Starlight.flac",
            "Muse",
            "Black Holes",
            "Starlight",
            idx,
        )
        assert tid1 == 1 and m1 == "path_unc_drive"

        # Nivel 2: Sufijo relativo (carpeta/archivo) cuando cambia el prefijo raíz
        tid2, m2 = match_plex_track_in_index(
            "/volume1/music_mount/AlbumB/02 - Lateralus.flac",
            "",
            "",
            "",
            idx,
        )
        assert tid2 == 2 and m2 == "path_tail"

        # Nivel 3: Metadatos exactos (artista + álbum + título) cuando la ruta es distinta
        tid3, m3 = match_plex_track_in_index(
            "/other/location/unknown.flac",
            "Tool; Guest",
            "Lateralus",
            "Lateralus",
            idx,
        )
        assert tid3 == 2 and m3 == "metadata_album"

        # Nivel 4: Fallback por (artista + título) con sufijo de edición / fuzzy
        tid4, m4 = match_plex_track_in_index(
            "/other/location/none.flac",
            "Opeth",
            "Different Album Name",
            "Unrated Track (Remastered)",
            idx,
        )
        assert tid4 == 3 and m4 == "metadata_fuzzy"


def test_plex_sqlite_readonly_and_snapshot_preserves_lastfm_scrobbles() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        local_db = tmp / "sonic_anima.db"
        plex_db = tmp / "com.plexapp.plugins.library.db"
        _seed_tracks_for_plex(local_db)

        # Seed Last.fm scrobbles on track 1 first
        save_lastfm_scrobbles_batch(
            [
                {
                    "track_id": 1,
                    "artist": "Muse",
                    "track_title": "Starlight",
                    "album": "Black Holes",
                    "timestamp_epoch": 1700000100,
                    "timestamp_iso": "2023-11-14T22:15:00+00:00",
                }
            ],
            db_path=local_db,
        )
        recalculate_and_relink_lastfm_stats(relink_orphans=False, db_path=local_db)

        # Create mock Plex SQLite database
        pconn = sqlite3.connect(str(plex_db))
        pconn.executescript(
            """
            CREATE TABLE metadata_items (
                id INTEGER PRIMARY KEY,
                parent_id INTEGER,
                metadata_type INTEGER,
                guid TEXT,
                title TEXT
            );
            CREATE TABLE media_items (id INTEGER PRIMARY KEY, metadata_item_id INTEGER);
            CREATE TABLE media_parts (id INTEGER PRIMARY KEY, media_item_id INTEGER, file TEXT);
            CREATE TABLE metadata_item_settings (
                id INTEGER PRIMARY KEY,
                account_id INTEGER,
                guid TEXT,
                rating REAL,
                view_count INTEGER,
                last_viewed_at INTEGER
            );
            """
        )
        pconn.executemany(
            "INSERT INTO metadata_items (id, parent_id, metadata_type, guid, title) VALUES (?, ?, ?, ?, ?);",
            [
                (10, None, 8, "plex://artist/muse", "Muse"),
                (11, 10, 9, "plex://album/bh", "Black Holes"),
                (12, 11, 10, "plex://track/starlight", "Starlight"),
                (20, None, 8, "plex://artist/tool", "Tool"),
                (21, 20, 9, "plex://album/lat", "Lateralus"),
                (22, 21, 10, "plex://track/lateralus", "Lateralus"),
            ],
        )
        pconn.executemany(
            "INSERT INTO media_items (id, metadata_item_id) VALUES (?, ?);",
            [(100, 12), (200, 22)],
        )
        pconn.executemany(
            "INSERT INTO media_parts (id, media_item_id, file) VALUES (?, ?, ?);",
            [
                (1000, 100, r"G:\Plex\Musica\ArtistA\AlbumA\01 - Starlight.flac"),
                (2000, 200, r"G:\Plex\Musica\ArtistB\AlbumB\02 - Lateralus.flac"),
            ],
        )
        pconn.executemany(
            "INSERT INTO metadata_item_settings (id, account_id, guid, rating, view_count, last_viewed_at) VALUES (?, ?, ?, ?, ?, ?);",
            [
                (1, 1, "plex://track/starlight", 10.0, 14, 1730000000),
                (2, 1, "plex://track/lateralus", 8.0, 3, 1720000000),
            ],
        )
        pconn.commit()
        pconn.close()

        svc = PlexRatingService()
        probe = asyncio.run(svc.test_connection(source_mode="sqlite", db_path=str(plex_db)))
        assert probe["ok"] is True
        assert probe["rated_tracks"] == 2

        fetched = svc.fetch_ratings_from_sqlite(db_path=str(plex_db))
        items = fetched["items"]
        assert len(items) == 2

        idx = build_local_plex_matcher_index(local_db)
        for it in items:
            tid, method = match_plex_track_in_index(
                it["file_path"], it["artist"], it["album"], it["track_title"], idx
            )
            it["track_id"] = tid
            it["match_method"] = method

        summary = replace_plex_ratings_snapshot(items, db_path=local_db)
        assert summary["stars_5_count"] == 1
        assert summary["stars_4plus_count"] == 2
        assert summary["matched_by_path"] == 2

        t1 = fetch_track_by_id(1) if False else None
        with get_db_connection(local_db) as conn:
            r1 = dict(conn.execute("SELECT user_rating, plex_view_count, user_play_count FROM tracks WHERE id = 1;").fetchone())
            r2 = dict(conn.execute("SELECT user_rating, plex_view_count, user_play_count FROM tracks WHERE id = 2;").fetchone())
            assert r1["user_rating"] == 5.0
            assert r1["plex_view_count"] == 14
            assert r1["user_play_count"] == 1  # Last.fm intacto
            assert r2["user_rating"] == 4.0
            assert r2["plex_view_count"] == 3

        # Recalcular Last.fm NO debe borrar user_rating de Plex
        recalculate_and_relink_lastfm_stats(relink_orphans=True, db_path=local_db)
        with get_db_connection(local_db) as conn:
            r1_after = conn.execute("SELECT user_rating FROM tracks WHERE id = 1;").fetchone()[0]
            assert r1_after == 5.0

        # Snapshot nuevo sin track 2 limpia su user_rating (si el usuario quitó las estrellas en Plex)
        replace_plex_ratings_snapshot([items[0]], db_path=local_db)
        with get_db_connection(local_db) as conn:
            r2_cleared = conn.execute("SELECT user_rating FROM tracks WHERE id = 2;").fetchone()[0]
            assert r2_cleared == 0.0

        # Re-vincular también funciona
        rel = recalculate_and_relink_plex_stats(relink_orphans=True, db_path=local_db)
        assert rel["stars_5_count"] == 1


def test_plex_http_api_parsing_and_rag_star_filters() -> None:
    svc = PlexRatingService()

    async def fake_request(server_url, token, path, params=None):
        if path == "/library/sections":
            return {
                "MediaContainer": {
                    "friendlyName": "NAS-Plex",
                    "Directory": [
                        {"key": "1", "type": "artist", "title": "Música"},
                        {"key": "2", "type": "movie", "title": "Películas"},
                    ],
                }
            }
        if path == "/library/sections/1/all":
            return {
                "MediaContainer": {
                    "totalSize": 2,
                    "size": 2,
                    "Metadata": [
                        {
                            "ratingKey": "501",
                            "guid": "plex://track/501",
                            "title": "Starlight",
                            "parentTitle": "Black Holes",
                            "grandparentTitle": "Muse",
                            "userRating": 10.0,
                            "viewCount": 7,
                            "lastViewedAt": 1730000000,
                            "Media": [{"Part": [{"file": r"G:\Plex\Musica\ArtistA\AlbumA\01 - Starlight.flac"}]}],
                        },
                        {
                            "ratingKey": "502",
                            "guid": "plex://track/502",
                            "title": "Lateralus",
                            "parentTitle": "Lateralus",
                            "grandparentTitle": "Tool",
                            "userRating": 8.0,
                            "viewCount": 2,
                            "Media": [{"Part": [{"file": r"G:\Plex\Musica\ArtistB\AlbumB\02 - Lateralus.flac"}]}],
                        },
                    ],
                }
            }
        raise AssertionError(f"Unexpected Plex path: {path}")

    with patch.object(svc, "_request_plex_json", side_effect=fake_request):
        res = asyncio.run(svc.fetch_ratings_from_api(server_url="http://192.0.2.10:32400", token="tok123"))
        assert res["tracks_scanned"] == 2
        assert res["rated_tracks_found"] == 2
        assert res["items"][0]["user_rating"] == 5.0
        assert res["items"][1]["user_rating"] == 4.0

    # Overlay + RAG natural language queries by Plex stars
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "rag_plex.db"
        _seed_tracks_for_plex(db_path)
        save_track_lyrics_atomic(
            track_id=1, lyrics_status="found", source="lrclib", language="en", is_synced=0,
            plain_lyrics="Hold you in my arms starlight shining bright", db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=1, llm_model="test", macro_theme_id=1, sub_topics=["Amor cósmico"],
            summary="Deseo estelar.", emotional_tone="Épico", lyric_valence=0.5,
            poetic_density=0.75, key_quote="Our hopes and expectations",
            embedding=compute_lyric_embedding("amor luz estrellas"), db_path=db_path,
        )
        save_track_lyrics_atomic(
            track_id=2, lyrics_status="found", source="lrclib", language="en", is_synced=0,
            plain_lyrics="Black then white are all I see in my infancy spiral out", db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=2, llm_model="test", macro_theme_id=5, sub_topics=["Espiral fibonacci"],
            summary="Trascendencia matemática.", emotional_tone="Filosófico", lyric_valence=0.1,
            poetic_density=0.88, key_quote="Spiral out keep going",
            embedding=compute_lyric_embedding("espiral mente universo"), db_path=db_path,
        )
        save_track_lyrics_atomic(
            track_id=3, lyrics_status="found", source="lrclib", language="en", is_synced=0,
            plain_lyrics="In my time of need shadow fades away", db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=3, llm_model="test", macro_theme_id=2, sub_topics=["Soledad"],
            summary="Melancolía acústica.", emotional_tone="Triste", lyric_valence=-0.6,
            poetic_density=0.70, key_quote="In my time of need",
            embedding=compute_lyric_embedding("soledad sombra"), db_path=db_path,
        )

        sig_before = get_lastfm_overlay_signature(db_path)
        with get_db_connection(db_path) as conn:
            conn.execute("UPDATE tracks SET user_rating = 5.0 WHERE id = 1;")
            conn.execute("UPDATE tracks SET user_rating = 4.0 WHERE id = 2;")
            conn.execute("UPDATE tracks SET user_rating = 0.0 WHERE id = 3;")
            conn.commit()
        from database import invalidate_lastfm_overlay_cache
        invalidate_lastfm_overlay_cache()
        sig_after = get_lastfm_overlay_signature(db_path)
        assert sig_after != sig_before

        ov_map = fetch_lastfm_overlay_map(db_path)
        assert ov_map[1]["user_rating"] == 5.0
        assert ov_map[2]["user_rating"] == 4.0

        import json
        import services.lyrics_llm_service as llm_svc
        import services.chatbot_agent as agent_svc

        # Validar que el modo heurístico eliminado falla explícitamente sin servidor LLM
        try:
            query_lyrics_chatbot(
                query="¿Qué canciones de 5 estrellas tengo en Plex?",
                backend="heuristic",
                db_path=db_path,
            )
            raise AssertionError("Se esperaba RuntimeError al solicitar backend='heuristic'")
        except RuntimeError:
            pass

        orig_resolve = llm_svc._resolve_backend_and_model_with_url
        orig_call_tools = agent_svc._call_llm_with_tools_sync
        try:
            llm_svc._resolve_backend_and_model_with_url = lambda *a, **kw: (
                "ollama",
                "qwen/qwen3.5-9b",
                "http://127.0.0.1:1234/v1",
            )

            def _mock_plex_agent(messages, base_url, model_name, tools, max_tokens, num_ctx, client):
                if len(messages) <= 2:
                    u_q = messages[-1]["content"].lower()
                    if "5 estrellas" in u_q:
                        args = {"min_rating": 5.0}
                    elif "4+ estrellas" in u_q:
                        args = {"only_favorites": True}
                    else:
                        args = {"only_unrated": True}
                    return (
                        "",
                        [{"id": "tc_plex", "type": "function", "function": {"name": "search_tracks_hybrid", "arguments": json.dumps(args)}}],
                        "tool_calls",
                    )
                return ("Pistas filtradas según tu biblioteca Plex.", [], "stop")

            agent_svc._call_llm_with_tools_sync = _mock_plex_agent

            res_5 = query_lyrics_chatbot(
                query="¿Qué canciones de 5 estrellas tengo en Plex?",
                backend="ollama",
                db_path=db_path,
            )
            assert res_5["matched_track_ids"] == [1]
            assert res_5["matched_tracks"][0]["user_rating"] == 5.0

            res_4plus = query_lyrics_chatbot(
                query="Muéstrame mis pistas con 4+ estrellas en Plex",
                backend="ollama",
                db_path=db_path,
            )
            assert set(res_4plus["matched_track_ids"]) == {1, 2}

            res_unrated = query_lyrics_chatbot(
                query="¿Qué canciones están sin puntuar en Plex?",
                backend="ollama",
                db_path=db_path,
            )
            assert res_unrated["matched_track_ids"] == [3]
        finally:
            llm_svc._resolve_backend_and_model_with_url = orig_resolve
            agent_svc._call_llm_with_tools_sync = orig_call_tools


def test_duplicate_plex_guid_and_conflict_upsert() -> None:
    """Regresión: dos pistas de Plex con mismo guid (ej. misma pista en dos ediciones/secciones) no deben fallar por UNIQUE."""
    svc = PlexRatingService()

    async def fake_request_dup(server_url, token, path, params=None):
        if path == "/library/sections":
            return {
                "MediaContainer": {
                    "friendlyName": "NAS-Plex",
                    "Directory": [{"key": "1", "type": "artist", "title": "Música"}],
                }
            }
        if path == "/library/sections/1/all":
            return {
                "MediaContainer": {
                    "totalSize": 2,
                    "size": 2,
                    "Metadata": [
                        {
                            "ratingKey": "9001",
                            "guid": "plex://track/shared-guid",
                            "title": "Starlight",
                            "parentTitle": "Black Holes",
                            "grandparentTitle": "Muse",
                            "userRating": 10.0,
                            "Media": [{"Part": [{"file": r"G:\Plex\Musica\ArtistA\AlbumA\01 - Starlight.flac"}]}],
                        },
                        {
                            "ratingKey": "9002",
                            "guid": "plex://track/shared-guid",
                            "title": "Starlight (Live)",
                            "parentTitle": "HAARP",
                            "grandparentTitle": "Muse",
                            "userRating": 8.0,
                            "Media": [{"Part": [{"file": r"G:\Plex\Musica\ArtistA\HAARP\01 - Starlight.flac"}]}],
                        },
                    ],
                }
            }
        raise AssertionError(f"Unexpected Plex path: {path}")

    with patch.object(svc, "_request_plex_json", side_effect=fake_request_dup):
        res = asyncio.run(svc.fetch_ratings_from_api(server_url="http://192.0.2.10:32400", token="tok"))
        items = res["items"]
        assert len(items) == 2
        assert items[0]["plex_key"] != items[1]["plex_key"]

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "dup_guid.db"
        _seed_tracks_for_plex(db_path)
        dup_items = [
            {
                "track_id": 1,
                "match_method": "path_unc_drive",
                "plex_key": "same-key",
                "file_path": r"G:\Plex\Musica\ArtistA\AlbumA\01 - Starlight.flac",
                "artist": "Muse",
                "album": "Black Holes",
                "track_title": "Starlight",
                "user_rating": 4.0,
                "view_count": 2,
            },
            {
                "track_id": 1,
                "match_method": "path_unc_drive",
                "plex_key": "same-key",
                "file_path": r"G:\Plex\Musica\ArtistA\AlbumA\01 - Starlight.flac",
                "artist": "Muse",
                "album": "Black Holes",
                "track_title": "Starlight",
                "user_rating": 5.0,
                "view_count": 5,
            },
        ]
        summary = replace_plex_ratings_snapshot(dup_items, db_path=db_path)
        assert summary["stars_5_count"] == 1


if __name__ == "__main__":
    test_schema_removes_loved_and_adds_plex_columns()
    test_plex_4_level_matcher_unc_drive_and_metadata()
    test_plex_sqlite_readonly_and_snapshot_preserves_lastfm_scrobbles()
    test_plex_http_api_parsing_and_rag_star_filters()
    test_duplicate_plex_guid_and_conflict_upsert()
    print("OK: all Plex integration tests passed!")
