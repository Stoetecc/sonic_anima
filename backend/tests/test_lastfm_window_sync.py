"""Pruebas unitarias e integración para la sincronización por ventana temporal de Last.fm."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, Iterator, List
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import database as db_mod
from services import lastfm_scrobble_service as lfm_mod


def _seed_tracks(db_path: Path) -> None:
    db_mod.init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    with db_mod.get_db_connection(db_path) as conn:
        rows = [
            (
                1,
                r"\\nas\music\Muse\Black Holes\01 - Starlight.flac",
                "01 - Starlight.flac",
                r"\\nas\music",
                "Starlight",
                "Muse",
                "Black Holes and Revelations",
                "Alternative Rock",
                2006,
                "FLAC",
                "{}",
                "COMPLETED",
                "DEEP",
                3,
                now_iso,
                now_iso,
            ),
            (
                2,
                r"\\nas\music\Opeth\Damnation\01 - Windowpane.flac",
                "01 - Windowpane.flac",
                r"\\nas\music",
                "Windowpane",
                "Opeth",
                "Damnation",
                "Progressive Rock",
                2003,
                "FLAC",
                "{}",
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


@contextmanager
def _patched_temp_db(db_path: Path) -> Iterator[None]:
    settings_store: Dict[str, str] = {
        "lastfm_api_key": "test_api_key_1234",
        "lastfm_username": "test_user",
    }

    def _get_setting(key: str, default: str | None = None) -> str | None:
        return settings_store.get(key, default)

    def _set_setting(key: str, value: str) -> None:
        settings_store[key] = value

    with (
        patch.object(lfm_mod, "get_app_setting", side_effect=_get_setting),
        patch.object(lfm_mod, "set_app_setting", side_effect=_set_setting),
        patch.object(
            lfm_mod,
            "build_local_tracks_matcher_index",
            side_effect=lambda: db_mod.build_local_tracks_matcher_index(db_path),
        ),
        patch.object(
            lfm_mod,
            "get_lastfm_max_scrobble_epoch",
            side_effect=lambda: db_mod.get_lastfm_max_scrobble_epoch(db_path),
        ),
        patch.object(
            lfm_mod,
            "get_lastfm_summary",
            side_effect=lambda: db_mod.get_lastfm_summary(db_path),
        ),
        patch.object(
            lfm_mod,
            "save_lastfm_scrobbles_batch",
            side_effect=lambda items: db_mod.save_lastfm_scrobbles_batch(items, db_path=db_path),
        ),
        patch.object(
            lfm_mod,
            "reconcile_lastfm_scrobbles_window",
            side_effect=lambda keys, from_ep, to_ep: db_mod.reconcile_lastfm_scrobbles_window(
                keys, from_ep, to_ep, db_path=db_path
            ),
        ),
        patch.object(
            lfm_mod,
            "recalculate_and_relink_lastfm_stats",
            side_effect=lambda relink=True: db_mod.recalculate_and_relink_lastfm_stats(
                relink_orphans=relink, db_path=db_path
            ),
        ),
        patch.object(lfm_mod.traza_sync_service, "is_configured", return_value=False),
    ):
        yield


def test_subtract_calendar_months() -> None:
    dt_may = datetime(2026, 5, 31, 14, 30, 0, tzinfo=timezone.utc)
    assert lfm_mod._subtract_calendar_months(dt_may, 1) == datetime(2026, 4, 30, 14, 30, 0, tzinfo=timezone.utc)

    dt_mar_non_leap = datetime(2025, 3, 31, 8, 0, 0, tzinfo=timezone.utc)
    assert lfm_mod._subtract_calendar_months(dt_mar_non_leap, 1) == datetime(2025, 2, 28, 8, 0, 0, tzinfo=timezone.utc)

    dt_mar_leap = datetime(2024, 3, 31, 8, 0, 0, tzinfo=timezone.utc)
    assert lfm_mod._subtract_calendar_months(dt_mar_leap, 1) == datetime(2024, 2, 29, 8, 0, 0, tzinfo=timezone.utc)

    dt_jan = datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
    assert lfm_mod._subtract_calendar_months(dt_jan, 4) == datetime(2025, 9, 15, 12, 0, 0, tzinfo=timezone.utc)


def test_recent_window_sync_reconciles_edits_deletions_and_preserves_older() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_recent.db"
        _seed_tracks(db_path)

        now_ts = int(datetime.now(timezone.utc).timestamp())
        old_ts = now_ts - (210 * 86400)  # ~7 meses atrás (fuera de ventana de 4 meses)
        recent_album_ts = now_ts - (15 * 86400)
        recent_edited_ts = now_ts - (10 * 86400)
        recent_deleted_ts = now_ts - (5 * 86400)

        # Sembrar estado previo en BD:
        # 1) Scrobble antiguo (>4 meses): no debe tocarse ni borrarse
        # 2) Scrobble reciente con álbum vacío que se actualizará in-place
        # 3) Scrobble reciente con artista/título antiguo que fue editado en Last.fm
        # 4) Scrobble reciente que fue eliminado en Last.fm
        db_mod.save_lastfm_scrobbles_batch(
            [
                {
                    "track_id": 1,
                    "artist": "Muse",
                    "track_title": "Starlight",
                    "album": "Old Album",
                    "timestamp_epoch": old_ts,
                    "timestamp_iso": lfm_mod._epoch_to_iso(old_ts),
                },
                {
                    "track_id": 2,
                    "artist": "Opeth",
                    "track_title": "Windowpane",
                    "album": "",
                    "timestamp_epoch": recent_album_ts,
                    "timestamp_iso": lfm_mod._epoch_to_iso(recent_album_ts),
                },
                {
                    "track_id": 1,
                    "artist": "Muse",
                    "track_title": "Starlight (Wrong Tag)",
                    "album": "Wrong",
                    "timestamp_epoch": recent_edited_ts,
                    "timestamp_iso": lfm_mod._epoch_to_iso(recent_edited_ts),
                },
                {
                    "track_id": 1,
                    "artist": "Muse",
                    "track_title": "Starlight",
                    "album": "Black Holes",
                    "timestamp_epoch": recent_deleted_ts,
                    "timestamp_iso": lfm_mod._epoch_to_iso(recent_deleted_ts),
                },
            ],
            db_path=db_path,
        )
        db_mod.recalculate_and_relink_lastfm_stats(relink_orphans=False, db_path=db_path)

        captured_calls: List[Dict[str, Any]] = []

        async def _mock_fetch_page(
            username: str,
            page: int = 1,
            limit: int = 200,
            from_uts: int | None = None,
            to_uts: int | None = None,
        ) -> Dict[str, Any]:
            captured_calls.append(
                {
                    "username": username,
                    "page": page,
                    "from_uts": from_uts,
                    "to_uts": to_uts,
                }
            )
            return {
                "page": 1,
                "total_pages": 1,
                "total_items": 2,
                "scrobbles": [
                    {
                        "artist": "Opeth",
                        "track_title": "Windowpane",
                        "album": "Damnation (Remaster)",
                        "timestamp_epoch": recent_album_ts,
                        "timestamp_iso": lfm_mod._epoch_to_iso(recent_album_ts),
                    },
                    {
                        "artist": "Muse",
                        "track_title": "Starlight",
                        "album": "Black Holes and Revelations",
                        "timestamp_epoch": recent_edited_ts,
                        "timestamp_iso": lfm_mod._epoch_to_iso(recent_edited_ts),
                    },
                ],
            }

        service = lfm_mod.LastFmScrobbleService()
        orchestrator = lfm_mod.LastFmSyncOrchestrator(service)

        with _patched_temp_db(db_path), patch.object(
            service, "fetch_recent_tracks_page", side_effect=_mock_fetch_page
        ):
            status = orchestrator.run_sync_blocking(mode="RECENT", relink_existing=True, months=4)

        assert status["state"] == "COMPLETED", status
        assert status["mode"] == "RECENT"
        assert status["window_months"] == 4
        assert status["scrobbles_removed"] == 2, f"Expected 2 removed (edited old key + deleted), got {status}"

        assert len(captured_calls) == 1
        assert captured_calls[0]["from_uts"] is not None
        assert captured_calls[0]["to_uts"] is not None
        assert old_ts < captured_calls[0]["from_uts"] < recent_album_ts

        with db_mod.get_db_connection(db_path) as conn:
            sc_rows = conn.execute(
                "SELECT artist, track_title, album, timestamp_epoch FROM user_scrobbles ORDER BY timestamp_epoch ASC;"
            ).fetchall()
            assert len(sc_rows) == 3, [dict(r) for r in sc_rows]
            assert int(sc_rows[0]["timestamp_epoch"]) == old_ts
            assert sc_rows[1]["artist"] == "Opeth"
            assert sc_rows[1]["album"] == "Damnation (Remaster)"
            assert sc_rows[2]["track_title"] == "Starlight"
            assert int(sc_rows[2]["timestamp_epoch"]) == recent_edited_ts

            t1 = conn.execute("SELECT user_play_count FROM tracks WHERE id = 1;").fetchone()
            t2 = conn.execute("SELECT user_play_count FROM tracks WHERE id = 2;").fetchone()
            # Muse Starlight: 1 antiguo intacto + 1 editado en ventana = 2 (el borrado ya no cuenta)
            assert int(t1["user_play_count"]) == 2, dict(t1)
            assert int(t2["user_play_count"]) == 1, dict(t2)


def test_aborted_recent_sync_does_not_delete_scrobbles() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_aborted.db"
        _seed_tracks(db_path)

        now_ts = int(datetime.now(timezone.utc).timestamp())
        recent_ts = now_ts - (3 * 86400)
        db_mod.save_lastfm_scrobbles_batch(
            [
                {
                    "track_id": 1,
                    "artist": "Muse",
                    "track_title": "Starlight",
                    "album": "Black Holes",
                    "timestamp_epoch": recent_ts,
                    "timestamp_iso": lfm_mod._epoch_to_iso(recent_ts),
                }
            ],
            db_path=db_path,
        )

        service = lfm_mod.LastFmScrobbleService()
        orchestrator = lfm_mod.LastFmSyncOrchestrator(service)

        async def _mock_fetch_and_stop(
            username: str,
            page: int = 1,
            limit: int = 200,
            from_uts: int | None = None,
            to_uts: int | None = None,
        ) -> Dict[str, Any]:
            # Simular corte a mitad de paginación (página 1 de 2)
            orchestrator.stop_sync()
            return {
                "page": 1,
                "total_pages": 2,
                "total_items": 250,
                "scrobbles": [
                    {
                        "artist": "Opeth",
                        "track_title": "Windowpane",
                        "album": "Damnation",
                        "timestamp_epoch": now_ts - 120,
                        "timestamp_iso": lfm_mod._epoch_to_iso(now_ts - 120),
                    }
                ],
            }

        with _patched_temp_db(db_path), patch.object(
            service, "fetch_recent_tracks_page", side_effect=_mock_fetch_and_stop
        ):
            status = orchestrator.run_sync_blocking(mode="RECENT", relink_existing=True, months=4)

        assert status["state"] == "STOPPED", status
        assert status["scrobbles_removed"] == 0

        with db_mod.get_db_connection(db_path) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM user_scrobbles;").fetchone()[0]
            assert int(cnt) == 2


def test_incremental_sync_keeps_max_uts_and_never_deletes() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_incremental.db"
        _seed_tracks(db_path)

        now_ts = int(datetime.now(timezone.utc).timestamp())
        prev_ts = now_ts - 3600
        db_mod.save_lastfm_scrobbles_batch(
            [
                {
                    "track_id": 1,
                    "artist": "Muse",
                    "track_title": "Starlight",
                    "album": "Black Holes",
                    "timestamp_epoch": prev_ts,
                    "timestamp_iso": lfm_mod._epoch_to_iso(prev_ts),
                }
            ],
            db_path=db_path,
        )

        captured: List[Dict[str, Any]] = []

        async def _mock_fetch_inc(
            username: str,
            page: int = 1,
            limit: int = 200,
            from_uts: int | None = None,
            to_uts: int | None = None,
        ) -> Dict[str, Any]:
            captured.append({"from_uts": from_uts, "to_uts": to_uts})
            return {"page": 1, "total_pages": 0, "total_items": 0, "scrobbles": []}

        service = lfm_mod.LastFmScrobbleService()
        orchestrator = lfm_mod.LastFmSyncOrchestrator(service)

        with _patched_temp_db(db_path), patch.object(
            service, "fetch_recent_tracks_page", side_effect=_mock_fetch_inc
        ):
            status = orchestrator.run_sync_blocking(mode="INCREMENTAL", relink_existing=True)

        assert status["state"] == "COMPLETED", status
        assert status["mode"] == "INCREMENTAL"
        assert status["window_months"] is None
        assert status["scrobbles_removed"] == 0
        assert captured == [{"from_uts": prev_ts + 1, "to_uts": None}]

        with db_mod.get_db_connection(db_path) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM user_scrobbles;").fetchone()[0]
            assert int(cnt) == 1


if __name__ == "__main__":
    test_subtract_calendar_months()
    test_recent_window_sync_reconciles_edits_deletions_and_preserves_older()
    test_aborted_recent_sync_does_not_delete_scrobbles()
    test_incremental_sync_keeps_max_uts_and_never_deletes()
    print("OK: test_lastfm_window_sync.py passed all checks.")
