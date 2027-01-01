"""Pruebas unitarias e integración para filtros cronológicos de user_scrobbles en el Chatbot RAG (issue #36)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import database as db_mod
from services.chatbot_agent import LibraryAgentToolbox, _as_date_range


def _iso_to_epoch(iso_str: str) -> int:
    return int(datetime.fromisoformat(iso_str.replace("Z", "+00:00")).timestamp())


def _seed_db(db_path: Path) -> List[Dict[str, Any]]:
    db_mod.init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    cur_ym = datetime.now(timezone.utc).strftime("%Y-%m")
    with db_mod.get_db_connection(db_path) as conn:
        tracks_rows = [
            (
                1,
                r"\\nas\music\ArtistA\Album1\01.flac",
                "01.flac",
                r"\\nas\music",
                "Summer Echoes",
                "Artist A",
                "Album 1",
                "Indie Rock",
                2022,
                "FLAC",
                "{}",
                "COMPLETED",
                "DEEP",
                3,
                10,
                "2026-11-15T20:00:00Z",
                now_iso,
                now_iso,
            ),
            (
                2,
                r"\\nas\music\ArtistB\Album2\02.flac",
                "02.flac",
                r"\\nas\music",
                "July Rain",
                "Artist B",
                "Album 2",
                "Post-Rock",
                2021,
                "FLAC",
                "{}",
                "COMPLETED",
                "DEEP",
                3,
                5,
                "2025-07-20T18:00:00Z",
                now_iso,
                now_iso,
            ),
            (
                3,
                r"\\nas\music\ArtistC\Album3\03.flac",
                "03.flac",
                r"\\nas\music",
                "Autumn Pulse",
                "Artist C",
                "Album 3",
                "Electronic",
                2024,
                "FLAC",
                "{}",
                "COMPLETED",
                "DEEP",
                3,
                4,
                "2026-11-10T12:00:00Z",
                now_iso,
                now_iso,
            ),
        ]
        conn.executemany(
            """
            INSERT INTO tracks (
                id, file_path, file_name, folder_root, title, artist, album, genre, year,
                format, scalar_metrics_json, status, preset_analyzed, preset_level,
                user_play_count, last_played_at, analyzed_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            tracks_rows,
        )

        # Letras en track_lyrics para probar get_full_track_lyrics
        conn.executemany(
            """
            INSERT INTO track_lyrics (track_id, plain_lyrics, lyrics_status, fetched_at)
            VALUES (?, ?, 'INDEXED', ?);
            """,
            [
                (1, "Warm light across the shoreline", now_iso),
                (2, "Rain falling softly in July", now_iso),
                (3, "Cold neon streets in November", now_iso),
            ],
        )

        # Scrobbles históricos:
        # - Track 1: 3 veces en 2025-07 (02, 10, 15) + 2 veces en 2025-02 (28) + 2 en 2026-11 + 16 en mes actual (para probar exclude_current_month)
        # - Track 2: 5 veces en 2025-07 (01, 05, 12, 18, 20)
        # - Track 3: 4 veces en 2026-11 (01, 04, 08, 10)
        scrobble_events: List[tuple] = []
        for ts in (
            "2025-07-02T10:00:00Z",
            "2025-07-10T14:00:00Z",
            "2025-07-15T19:00:00Z",
            "2025-02-28T09:00:00Z",
            "2025-02-28T10:00:00Z",
            "2026-11-05T11:00:00Z",
            "2026-11-15T20:00:00Z",
        ):
            scrobble_events.append((1, "Artist A", "Summer Echoes", "Album 1", _iso_to_epoch(ts), ts, now_iso))

        for day in range(1, 17):
            ts = f"{cur_ym}-{day:02d}T12:00:00Z"
            scrobble_events.append((1, "Artist A", "Summer Echoes", "Album 1", _iso_to_epoch(ts), ts, now_iso))

        for ts in (
            "2025-07-01T08:00:00Z",
            "2025-07-05T12:00:00Z",
            "2025-07-12T15:00:00Z",
            "2025-07-18T17:00:00Z",
            "2025-07-20T18:00:00Z",
        ):
            scrobble_events.append((2, "Artist B", "July Rain", "Album 2", _iso_to_epoch(ts), ts, now_iso))

        for ts in (
            "2026-11-01T10:00:00Z",
            "2026-11-04T11:00:00Z",
            "2026-11-08T12:00:00Z",
            "2026-11-10T12:00:00Z",
        ):
            scrobble_events.append((3, "Artist C", "Autumn Pulse", "Album 3", _iso_to_epoch(ts), ts, now_iso))

        conn.executemany(
            """
            INSERT INTO user_scrobbles (
                track_id, artist, track_title, album, timestamp_epoch, timestamp_iso, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            scrobble_events,
        )
        conn.commit()

    return [
        {
            "id": 1,
            "title": "Summer Echoes",
            "artist": "Artist A",
            "album": "Album 1",
            "year": 2022,
            "genre": "Indie Rock",
            "macro_genre": "Rock",
            "clean_subgenres": ["Indie Rock"],
            "external_tags": [],
            "bpm": 120.0,
            "camelot_code": "8A",
            "tonal_mode": 0,
            "user_rating": 4.5,
            "user_play_count": 10,
            "last_played_at": "2026-11-15T20:00:00Z",
            "file_added_at": "2024-01-10T00:00:00Z",
            "plain_snippet": "Warm light across the shoreline",
        },
        {
            "id": 2,
            "title": "July Rain",
            "artist": "Artist B",
            "album": "Album 2",
            "year": 2021,
            "genre": "Post-Rock",
            "macro_genre": "Rock",
            "clean_subgenres": ["Post-Rock"],
            "external_tags": [],
            "bpm": 95.0,
            "camelot_code": "4A",
            "tonal_mode": 0,
            "user_rating": 4.0,
            "user_play_count": 5,
            "last_played_at": "2025-07-20T18:00:00Z",
            "file_added_at": "2024-01-10T00:00:00Z",
            "plain_snippet": "Rain falling softly in July",
        },
        {
            "id": 3,
            "title": "Autumn Pulse",
            "artist": "Artist C",
            "album": "Album 3",
            "year": 2024,
            "genre": "Electronic",
            "macro_genre": "Electronic",
            "clean_subgenres": ["Electronic"],
            "external_tags": [],
            "bpm": 128.0,
            "camelot_code": "11B",
            "tonal_mode": 1,
            "user_rating": 3.5,
            "user_play_count": 4,
            "last_played_at": "2026-11-10T12:00:00Z",
            "file_added_at": "2025-01-01T00:00:00Z",
            "plain_snippet": "Cold neon streets in November",
        },
    ]


def run_tests() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_scrobbles_rag.db"
        corpus = _seed_db(db_path)

        # 1. Helper SQL: conteos por rango incluyendo mes de febrero normalizado con día 31
        feb_rng = _as_date_range(["2025-02", "2025-02"])
        assert feb_rng == ("2025-02-01", "2025-02-31"), f"Rango inesperado: {feb_rng}"
        feb_counts = db_mod.fetch_scrobble_counts_by_track_in_range(feb_rng[0], feb_rng[1], db_path=db_path)
        assert set(feb_counts.keys()) == {1}, f"Se esperaba solo track 1 en Feb 2025: {feb_counts}"
        assert feb_counts[1]["period_plays"] == 2
        assert feb_counts[1]["first_played_in_period"] == "2025-02-28"

        july_counts = db_mod.fetch_scrobble_counts_by_track_in_range("2025-07-01", "2025-07-31", db_path=db_path)
        assert july_counts[1]["period_plays"] == 3
        assert july_counts[2]["period_plays"] == 5
        assert 3 not in july_counts

        # 2. Picos mensuales: excluye mes actual y respeta min_scrobbles
        peaks = db_mod.fetch_scrobble_monthly_peaks(limit=5, exclude_current_month=True, min_scrobbles=6, db_path=db_path)
        assert len(peaks) == 2
        assert peaks[0] == {"month": "2025-07", "scrobbles": 8, "unique_tracks": 2}
        assert peaks[1] == {"month": "2026-11", "scrobbles": 6, "unique_tracks": 2}

        # 3. Toolbox: diferencia entre last_played_date_range y played_date_range
        bundle = {
            "corpus": corpus,
            "emb_matrix": np.zeros((len(corpus), 768), dtype=np.float32),
            "lyric_valid_mask": np.ones(len(corpus), dtype=bool),
            "artist_catalog": [],
            "album_catalog": [],
            "track_catalog": [],
            "genre_catalog": [],
        }
        toolbox = LibraryAgentToolbox(bundle=bundle, db_path=db_path)

        # last_played_date_range en julio 2025 solo ve Track 2 (Track 1 se escuchó después en 2026-11)
        res_last = toolbox.tool_search_tracks_hybrid({
            "last_played_date_range": ["2025-07-01", "2025-07-31"],
        })
        assert [t["track_id"] for t in res_last["tracks"]] == [2]

        # played_date_range en julio 2025 encuentra Track 2 y Track 1, ordenados por plays del periodo
        res_period = toolbox.tool_search_tracks_hybrid({
            "played_date_range": ["2025-07", "2025-07"],
            "sort_by": "most_played_in_period",
        })
        assert [t["track_id"] for t in res_period["tracks"]] == [2, 1]
        assert res_period["period_total_scrobbles"] == 8
        t2, t1 = res_period["tracks"][0], res_period["tracks"][1]
        assert t2["period_play_count"] == 5
        assert t2["first_played_in_period"] == "2025-07-01"
        assert t2["last_played_in_period"] == "2025-07-20"
        assert t1["period_play_count"] == 3
        assert t1["user_play_count"] == 10
        assert t1["last_played_at"] == "2026-11-15"

        # Filtro played_in_period_min_plays=4 descarta Track 1 (solo 3 en julio 2025)
        res_min = toolbox.tool_search_tracks_hybrid({
            "played_date_range": ["2025-07-01", "2025-07-31"],
            "played_in_period_min_plays": 4,
        })
        assert [t["track_id"] for t in res_min["tracks"]] == [2]

        # 4. get_full_track_lyrics incluye user_play_count y last_played_at
        res_lyr = toolbox.tool_get_full_track_lyrics({"track_ids": [1, 2]})
        assert len(res_lyr["tracks"]) == 2
        assert res_lyr["tracks"][0]["user_play_count"] == 10
        assert res_lyr["tracks"][0]["last_played_at"] == "2026-11-15"
        assert res_lyr["tracks"][1]["last_played_at"] == "2025-07-20"

    print("OK: todas las pruebas de filtros cronologicos user_scrobbles pasaron.")


if __name__ == "__main__":
    run_tests()
