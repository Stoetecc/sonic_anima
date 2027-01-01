"""Pruebas de integración de Sonic Anima con Traza (/api/v1/music/*)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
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
from services import plex_rating_service as plex_mod
from services import traza_sync_service as tz_mod


def _seed_library(db_path: Path) -> None:
    db_mod.init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    with db_mod.get_db_connection(db_path) as conn:
        sm1 = json.dumps(
            {
                "duration_sec": 562.0,
                "bpm": 112.4,
                "bpm_neural": 112.6,
                "beat_stability": 0.84,
                "lufs_integrated_approx": -9.2,
                "dynamic_range_db": 8.4,
                "rms_energy_mean": 0.24,
                "onset_density_per_sec": 4.2,
                "percussive_ratio": 0.48,
                "harmonic_ratio": 0.52,
                "spectral_centroid_mean": 2300.0,
                "zero_crossing_rate_mean": 0.09,
                "tonal_mode": 0.0,
                "vocal_score": 0.65,
            }
        )
        conn.execute(
            """
            INSERT INTO tracks (
                id, file_path, file_name, folder_root, title, artist, album, genre,
                musical_key, camelot_code, is_live, is_instrumental,
                preset_analyzed, preset_level, status, scalar_metrics_json,
                macro_genre, clean_subgenres_json, analyzed_at, updated_at
            ) VALUES (
                1, 'D:\\Music\\Tool\\Lateralus\\09 - Lateralus.flac',
                '09 - Lateralus.flac', 'D:\\Music',
                'Lateralus', 'Tool', 'Lateralus', 'Progressive Metal',
                'D Minor', '7A', 0, 0,
                'DEEP', 3, 'COMPLETED', ?,
                'Metal', '["Progressive Metal", "Art Metal"]', ?, ?
            );
            """,
            (sm1, now_iso, now_iso),
        )
        conn.execute(
            """
            INSERT INTO track_lyrics (
                track_id, lyrics_status, llm_status, macro_theme_id,
                emotional_tone, lyric_valence, llm_analyzed_at
            ) VALUES (1, 'FOUND', 'COMPLETED', 8, 'Intenso y místico', -0.2, ?);
            """,
            (now_iso,),
        )
        conn.commit()


@contextmanager
def _patched_temp_env(db_path: Path, settings_store: Dict[str, str]) -> Iterator[tz_mod.TrazaSyncService]:
    svc = tz_mod.TrazaSyncService()

    def _get_setting(key: str, default: str | None = None) -> str | None:
        return settings_store.get(key, default)

    def _set_setting(key: str, value: str) -> None:
        settings_store[key] = value

    with (
        patch.object(tz_mod, "get_app_setting", side_effect=_get_setting),
        patch.object(tz_mod, "set_app_setting", side_effect=_set_setting),
        patch.object(
            tz_mod,
            "export_tracks_features_for_traza",
            side_effect=lambda since=None, lim=500, off=0: db_mod.export_tracks_features_for_traza(
                since, lim, off, db_path=db_path
            ),
        ),
        patch.object(
            tz_mod,
            "save_traza_resolved_track_ids",
            side_effect=lambda mapping: db_mod.save_traza_resolved_track_ids(mapping, db_path=db_path),
        ),
        patch.object(
            tz_mod,
            "apply_traza_track_ratings",
            side_effect=lambda items, matcher=None: db_mod.apply_traza_track_ratings(
                items, matcher, db_path=db_path
            ),
        ),
        patch.object(
            tz_mod,
            "build_local_tracks_matcher_index",
            side_effect=lambda: db_mod.build_local_tracks_matcher_index(db_path),
        ),
        patch.object(
            tz_mod,
            "get_traza_sync_summary",
            side_effect=lambda: db_mod.get_traza_sync_summary(db_path),
        ),
        patch.object(lfm_mod, "traza_sync_service", svc),
        patch.object(lfm_mod, "get_app_setting", side_effect=_get_setting),
        patch.object(lfm_mod, "set_app_setting", side_effect=_set_setting),
        patch.object(
            lfm_mod,
            "build_local_tracks_matcher_index",
            side_effect=lambda: db_mod.build_local_tracks_matcher_index(db_path),
        ),
        patch.object(
            lfm_mod,
            "build_local_plex_matcher_index",
            side_effect=lambda: db_mod.build_local_plex_matcher_index(db_path),
        ),
        patch.object(
            lfm_mod,
            "get_traza_track_id_map",
            side_effect=lambda: db_mod.get_traza_track_id_map(db_path),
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
            "save_traza_resolved_track_ids",
            side_effect=lambda mapping: db_mod.save_traza_resolved_track_ids(mapping, db_path=db_path),
        ),
        patch.object(
            lfm_mod,
            "reconcile_lastfm_scrobbles_window",
            side_effect=lambda keys, f_ep, t_ep: db_mod.reconcile_lastfm_scrobbles_window(
                keys, f_ep, t_ep, db_path=db_path
            ),
        ),
        patch.object(
            lfm_mod,
            "recalculate_and_relink_lastfm_stats",
            side_effect=lambda relink=True: db_mod.recalculate_and_relink_lastfm_stats(
                relink_orphans=relink, db_path=db_path
            ),
        ),
    ):
        yield svc


def test_traza_incremental_scrobble_sync_and_feature_push_no_direct_lastfm() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_traza.db"
        _seed_library(db_path)

        settings_store: Dict[str, str] = {
            "traza_api_url": "https://traza.example.test",
            "traza_api_token": "traza_api_test_secret",
            "lastfm_api_key": "should_not_be_called",
            "lastfm_username": "test_listener",
        }

        calls: List[str] = []
        pushed_batches: List[Dict[str, Any]] = []

        with _patched_temp_env(db_path, settings_store) as svc:
            async def _mock_request(
                method: str,
                path: str,
                params: Dict[str, Any] | None = None,
                json_body: Dict[str, Any] | None = None,
                override_url: str | None = None,
                override_token: str | None = None,
            ) -> Dict[str, Any]:
                calls.append(f"{method} {path}")
                if path == "/api/v1/music/sync":
                    return {"ok": True, "synced": True, "insertedScrobbles": 1}
                if path == "/api/v1/music/scrobbles":
                    return {
                        "items": [
                            {
                                "scrobbleId": 9001,
                                "startedAt": 1765648100,
                                "endedAt": 1765648662,
                                "durationMs": 562000,
                                "isEstimatedDuration": False,
                                "ingestedAt": 1765648700,
                                "source": "lastfm",
                                "track": {
                                    "trackId": 3104,
                                    "title": "Lateralus",
                                    "artistName": "Tool",
                                    "albumTitle": "Lateralus",
                                    "normKey": "tool::lateralus",
                                    "plexFilePath": "/music/Tool/Lateralus/09 - Lateralus.flac",
                                    "rating": 5,
                                    "hasFeatures": False,
                                },
                            }
                        ],
                        "nextAfterId": 9001,
                        "hasMore": False,
                    }
                if path == "/api/v1/music/tracks":
                    return {
                        "items": [
                            {
                                "trackId": 3104,
                                "title": "Lateralus",
                                "artistName": "Tool",
                                "albumTitle": "Lateralus",
                                "plexFilePath": "/music/Tool/Lateralus/09 - Lateralus.flac",
                                "rating": 5,
                            }
                        ],
                        "nextAfterId": 3104,
                        "hasMore": False,
                    }
                if path == "/api/v1/music/features/batch":
                    assert json_body is not None
                    pushed_batches.append(json_body)
                    return {
                        "ok": True,
                        "processed": len(json_body["items"]),
                        "matched": len(json_body["items"]),
                        "created": 0,
                        "unmatchedCount": 0,
                        "resolved": [{"clientRef": "1", "trackId": 3104, "matchedBy": "trackId"}],
                    }
                raise AssertionError(f"Unexpected path: {path}")

            lfm_svc = lfm_mod.LastFmScrobbleService()
            lfm_orch = lfm_mod.LastFmSyncOrchestrator(lfm_svc)

            with (
                patch.object(svc, "_request", side_effect=_mock_request),
                patch.object(
                    lfm_svc,
                    "fetch_recent_tracks_page",
                    side_effect=AssertionError("Must NOT call Last.fm directly when Traza is configured!"),
                ),
            ):
                status = lfm_orch.run_sync_blocking(mode="INCREMENTAL", relink_existing=True)

        assert status["state"] == "COMPLETED", status
        assert status["traza_enabled"] is True
        assert status["scrobbles_inserted"] == 1
        assert status["scrobbles_matched"] == 1
        assert settings_store.get("traza_last_scrobble_id") == "9001"
        assert "POST /api/v1/music/sync" in calls
        assert "GET /api/v1/music/scrobbles" in calls
        assert "GET /api/v1/music/tracks" in calls
        assert "POST /api/v1/music/features/batch" in calls

        assert len(pushed_batches) == 1
        feat_item = pushed_batches[0]["items"][0]
        assert feat_item["trackId"] == 3104
        assert feat_item["bpm"] == 112.6
        assert 0.0 <= feat_item["valence"] <= 1.0
        assert feat_item["lyricTheme"] == "spirituality_faith"
        assert feat_item["macroGenre"] == "Metal"

        with db_mod.get_db_connection(db_path) as conn:
            tr = conn.execute("SELECT user_play_count, user_rating, traza_track_id FROM tracks WHERE id = 1;").fetchone()
            assert int(tr["user_play_count"]) == 1
            assert float(tr["user_rating"]) == 5.0
            assert int(tr["traza_track_id"]) == 3104
            sc = conn.execute("SELECT traza_scrobble_id FROM user_scrobbles WHERE track_id = 1;").fetchone()
            assert int(sc["traza_scrobble_id"]) == 9001


def test_traza_bidirectional_rating_push_from_sonic_anima() -> None:
    import asyncio

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_traza_rate.db"
        _seed_library(db_path)
        db_mod.save_traza_resolved_track_ids({1: 3104}, db_path=db_path)

        settings_store: Dict[str, str] = {
            "traza_api_url": "https://traza.example.test",
            "traza_api_token": "traza_api_test_secret",
        }
        pushed_ratings: List[Dict[str, Any]] = []

        with _patched_temp_env(db_path, settings_store) as svc:
            async def _mock_request(
                method: str,
                path: str,
                params: Dict[str, Any] | None = None,
                json_body: Dict[str, Any] | None = None,
                override_url: str | None = None,
                override_token: str | None = None,
            ) -> Dict[str, Any]:
                assert method == "POST"
                assert path == "/api/v1/music/ratings"
                assert json_body is not None
                pushed_ratings.append(json_body)
                return {
                    "ok": True,
                    "updated": 1,
                    "results": [{"trackId": 3104, "rating": json_body["rating"], "syncedToPlex": True}],
                }

            plex_svc = plex_mod.PlexRatingService()
            orig_get_local_traza_id = db_mod.get_local_track_traza_id
            with (
                patch.object(svc, "_request", side_effect=_mock_request),
                patch.object(plex_mod, "get_app_setting", side_effect=lambda k, d=None: None),
                patch.object(
                    plex_mod,
                    "get_track_plex_info",
                    side_effect=lambda tid: db_mod.get_track_plex_info(tid, db_path=db_path),
                ),
                patch.object(
                    plex_mod,
                    "update_track_user_rating",
                    side_effect=lambda *args, **kwargs: db_mod.update_track_user_rating(*args, db_path=db_path, **kwargs),
                ),
                patch("services.traza_sync_service.traza_sync_service", svc),
                patch("services.plex_rating_service.get_local_track_traza_id", side_effect=lambda tid: orig_get_local_traza_id(tid, db_path=db_path)),
            ):
                res = asyncio.run(plex_svc.set_track_rating(1, 4.0))

        assert res["user_rating"] == 4.0
        assert res["traza_synced"] is True
        assert res["plex_synced"] is True
        assert len(pushed_ratings) == 1
        assert pushed_ratings[0]["trackId"] == 3104
        assert pushed_ratings[0]["rating"] == 4
        assert pushed_ratings[0]["propagateToPlex"] is True


if __name__ == "__main__":
    test_traza_incremental_scrobble_sync_and_feature_push_no_direct_lastfm()
    test_traza_bidirectional_rating_push_from_sonic_anima()
    print("OK: test_traza_integration.py passed all checks.")
