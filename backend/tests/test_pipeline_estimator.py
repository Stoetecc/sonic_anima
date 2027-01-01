"""Pruebas unitarias para el estimador de tiempos, delta en disco y conteo de carga del pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import PRESET_QUALITY_RANK
from database import (
    count_pipeline_workload,
    get_canonical_folder_root,
    get_db_connection,
    init_db,
    invalidate_disk_delta_cache,
    scan_folder_disk_delta,
)
from services import pipeline_estimator


def test_count_pipeline_workload() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "test_estimator.db"
        init_db(db_path)

        folder = get_canonical_folder_root(r"M:\Music\Collection_NonExistent_UnitTest")
        now_iso = datetime.now(timezone.utc).isoformat()
        mert_blob = b"\x01" * 32
        clap_ok_blob = b"\x02" * 2048
        clap_fallback_64d_blob = b"\x03" * 256

        rows = []
        # 5 pistas DEEP completadas (preset_level=3 + mert_embedding_blob >= 10 bytes + CLAP 512D = 2048 bytes)
        for idx in range(5):
            rows.append(
                (
                    f"{folder}\\AlbumA\\deep_{idx}.flac",
                    f"deep_{idx}.flac",
                    folder,
                    "COMPLETED",
                    "DEEP",
                    3,
                    mert_blob,
                    clap_ok_blob,
                    "{}",
                    now_iso,
                )
            )
        # 2 pistas DEEP con respaldo estadístico 64D (256 bytes != 2048 bytes)
        for idx in range(2):
            rows.append(
                (
                    f"{folder}\\AlbumB\\deep_fb64_{idx}.flac",
                    f"deep_fb64_{idx}.flac",
                    folder,
                    "COMPLETED",
                    "DEEP",
                    3,
                    mert_blob,
                    clap_fallback_64d_blob,
                    "{}",
                    now_iso,
                )
            )
        # 4 pistas FAST completadas (preset_level=1)
        for idx in range(4):
            rows.append(
                (
                    f"{folder}\\AlbumC\\fast_{idx}.flac",
                    f"fast_{idx}.flac",
                    folder,
                    "COMPLETED",
                    "FAST",
                    1,
                    None,
                    None,
                    "{}",
                    now_iso,
                )
            )
        # 3 pistas PENDING en una carpeta de álbum nuevo ya registrada en SQLite
        for idx in range(3):
            rows.append(
                (
                    f"{folder}\\NewPendingAlbum\\pending_{idx}.flac",
                    f"pending_{idx}.flac",
                    folder,
                    "PENDING",
                    "NONE",
                    0,
                    None,
                    None,
                    "{}",
                    now_iso,
                )
            )

        with get_db_connection(db_path) as conn:
            conn.executemany(
                """
                INSERT INTO tracks (
                    file_path, file_name, folder_root, status,
                    preset_analyzed, preset_level, mert_embedding_blob,
                    deep_embedding_blob, external_metadata_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows,
            )
            conn.commit()

        wl_deep_up = count_pipeline_workload(folder, PRESET_QUALITY_RANK["DEEP"], "UPGRADE_QUALITY", db_path=db_path)
        assert wl_deep_up["audio_pending"] == 9, f"Esperado 9 (2 fb64 + 4 fast + 3 pending), recibido {wl_deep_up}"
        assert wl_deep_up["new_unanalyzed"] == 3, f"Esperado 3, recibido {wl_deep_up}"
        assert wl_deep_up["folder_total"] == 14
        assert wl_deep_up["uncaptured_album_candidates"] == 4, wl_deep_up

        wl_deep_new = count_pipeline_workload(folder, PRESET_QUALITY_RANK["DEEP"], "UNANALYZED_ONLY", db_path=db_path)
        assert wl_deep_new["audio_pending"] == 3, f"Esperado 3, recibido {wl_deep_new}"

        wl_fast_up = count_pipeline_workload(folder, PRESET_QUALITY_RANK["FAST"], "UPGRADE_QUALITY", db_path=db_path)
        assert wl_fast_up["audio_pending"] == 3, f"Esperado 3, recibido {wl_fast_up}"

    print("[OK] test_count_pipeline_workload")


def test_rate_samples_harmonic_ema_and_thresholds() -> None:
    store: dict[str, str] = {}
    pipeline_estimator.invalidate_cache()

    def fake_get(key: str, default: str | None = None) -> str | None:
        return store.get(key, default)

    def fake_set(key: str, val: str) -> None:
        store[key] = val

    with patch.object(pipeline_estimator, "get_app_setting", side_effect=fake_get), patch.object(
        pipeline_estimator, "set_app_setting", side_effect=fake_set
    ):
        # Muestra demasiado pequeña (< 4 items para enrichment): debe ignorarse
        pipeline_estimator.record_rate_sample("enrichment", 2, 100.0)
        val, src, samples = pipeline_estimator.get_metric("enrichment")
        assert src == "default" and samples == 0

        # Primera muestra rápida (ej. caché: 100 pistas en 10s = 10.0 t/s -> 0.10 s/item)
        pipeline_estimator.record_rate_sample("enrichment", 100, 10.0)
        val, src, samples = pipeline_estimator.get_metric("enrichment")
        assert src == "measured" and samples == 1 and abs(val - 10.0) < 1e-4, (val, src, samples)

        # Segunda muestra lenta real (100 pistas en 400s = 0.25 t/s -> 4.00 s/item):
        # EMA en espacio seg/item: 0.35 * 4.0 + 0.65 * 0.1 = 1.465 s/item -> rate = 1 / 1.465 = 0.6826 t/s
        # (evita el sesgo aritmético 0.35*0.25 + 0.65*10 = 6.59 t/s que subestimaba ~10x)
        pipeline_estimator.record_rate_sample("enrichment", 100, 400.0)
        val, src, samples = pipeline_estimator.get_metric("enrichment")
        expected_harmonic = 1.0 / (0.35 * 4.0 + 0.65 * 0.1)
        assert src == "measured" and samples == 2 and abs(val - expected_harmonic) < 1e-3, (
            val,
            expected_harmonic,
        )

        # album_llm debe aceptar lotes de 1 solo álbum (>= 2.0s)
        pipeline_estimator.record_rate_sample("album_llm", 1, 20.0)
        alb_val, alb_src, alb_samples = pipeline_estimator.get_metric("album_llm")
        assert alb_src == "measured" and alb_samples == 1 and abs(alb_val - 0.05) < 1e-4

        # scan debe aceptar escaneos rápidos (< 5s, p. ej. 28000 archivos en 2.0s)
        pipeline_estimator.record_rate_sample("scan", 28000, 2.0)
        sc_val, sc_src, sc_samples = pipeline_estimator.get_metric("scan")
        assert sc_src == "measured" and sc_samples == 1 and abs(sc_val - 14000.0) < 1.0

    pipeline_estimator.invalidate_cache()
    print("[OK] test_rate_samples_harmonic_ema_and_thresholds")


def test_scan_folder_disk_delta_and_estimate() -> None:
    store: dict[str, str] = {}
    pipeline_estimator.invalidate_cache()

    def fake_get(key: str, default: str | None = None) -> str | None:
        return store.get(key, default)

    def fake_set(key: str, val: str) -> None:
        store[key] = val

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "lib.db"
        music_root = Path(tmp_dir) / "MusicLib"
        (music_root / "ExistingArtist" / "ExistingAlbum").mkdir(parents=True)
        (music_root / "NewArtist1" / "NewAlbum1").mkdir(parents=True)
        (music_root / "NewArtist2" / "NewAlbum2").mkdir(parents=True)

        existing_files = []
        for idx in range(4):
            fp = music_root / "ExistingArtist" / "ExistingAlbum" / f"0{idx+1}.flac"
            fp.write_bytes(b"fLaC_dummy")
            existing_files.append(fp)

        # Crear 10 archivos nuevos en disco repartidos en 2 álbumes nuevos (sin registrar aún en SQLite)
        for idx in range(6):
            (music_root / "NewArtist1" / "NewAlbum1" / f"track_{idx+1}.flac").write_bytes(b"fLaC_new")
        for idx in range(4):
            (music_root / "NewArtist2" / "NewAlbum2" / f"song_{idx+1}.mp3").write_bytes(b"ID3_new")

        init_db(db_path)
        canon_root = get_canonical_folder_root(str(music_root))
        now_iso = datetime.now(timezone.utc).isoformat()
        mert_blob = b"\x01" * 32
        clap_ok_blob = b"\x02" * 2048

        with get_db_connection(db_path) as conn:
            for idx, fp in enumerate(existing_files, start=1):
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, artist, album, status,
                        preset_analyzed, preset_level, mert_embedding_blob,
                        deep_embedding_blob, external_metadata_json, updated_at
                    )
                    VALUES (?, ?, ?, ?, 'ExistingArtist', 'ExistingAlbum', 'COMPLETED', 'DEEP', 3, ?, ?, '{"status": "ENRICHED"}', ?);
                    """,
                    (idx, str(fp), fp.name, canon_root, mert_blob, clap_ok_blob, now_iso),
                )
                conn.execute(
                    """
                    INSERT INTO track_lyrics (track_id, lyrics_status, plain_lyrics, llm_status, llm_analyzed_at)
                    VALUES (?, 'found', 'Letra existente de prueba suficientemente larga', 'analyzed', ?);
                    """,
                    (idx, now_iso),
                )
            conn.execute(
                """
                INSERT INTO lyric_albums (artist_norm, album_norm, artist_name, album_name, llm_status, llm_analyzed_at)
                VALUES ('existingartist', 'existingalbum', 'ExistingArtist', 'ExistingAlbum', 'analyzed', ?);
                """,
                (now_iso,),
            )
            conn.commit()

        invalidate_disk_delta_cache()
        delta = scan_folder_disk_delta(canon_root, db_path=db_path)
        assert delta["disk_scanned"] is True, delta
        assert delta["disk_total_files"] == 14, delta
        assert delta["disk_new_files"] == 10, delta
        assert delta["disk_new_album_dirs"] == 2, delta

        wl = count_pipeline_workload(canon_root, PRESET_QUALITY_RANK["DEEP"], "UPGRADE_QUALITY", db_path=db_path)
        assert wl["audio_pending"] == 0  # En SQLite todavía hay 0 pendientes

        empty_lyr = {
            "total_completed_tracks": 4,
            "instrumental_tracks": 0,
            "lyrics_pending": 0,
            "lyrics_found": 4,
            "lyrics_not_found": 0,
            "llm_pending": 0,
            "albums_eligible": 1,
            "albums_analyzed": 1,
        }

        with patch.object(pipeline_estimator, "get_app_setting", side_effect=fake_get), patch.object(
            pipeline_estimator, "set_app_setting", side_effect=fake_set
        ), patch.object(
            pipeline_estimator, "count_pipeline_workload", return_value=wl
        ), patch.object(
            pipeline_estimator, "scan_folder_disk_delta", return_value=delta
        ), patch.object(
            pipeline_estimator, "get_lyrics_library_summary", return_value=empty_lyr
        ):
            est = pipeline_estimator.build_pipeline_estimate(
                folder_path=canon_root,
                preset="DEEP",
                policy="UPGRADE_QUALITY",
                include_enrichment=True,
                include_lastfm_sync=False,
                include_plex_sync=False,
                include_projections=True,
                full_constellation_sweep=True,
                include_lyrics_rag=True,
                include_lyrics_llm=True,
            )
            assert est["nothing_to_do"] is False, est
            by_id = {p["id"]: p for p in est["phases"]}
            assert by_id["scan"]["items"] == 14
            assert by_id["audio"]["items"] == 10
            # 65s startup + 10 / 0.55 = 83.2s
            assert by_id["audio"]["seconds"] >= 80.0, by_id["audio"]
            assert by_id["enrichment"]["items"] == 10
            assert by_id["lyrics_capture"]["items"] == 10
            assert by_id["lyrics_llm"]["items"] >= 9
            assert by_id["album_llm"]["items"] == 2, by_id["album_llm"]
            assert by_id["album_llm"]["seconds"] > 0.0
            assert est["audio_by_preset"]["DEEP"]["items"] == 10
            assert est["audio_by_preset"]["FAST"]["items"] == 10

    pipeline_estimator.invalidate_cache()
    print("[OK] test_scan_folder_disk_delta_and_estimate")


def test_build_pipeline_estimate_cache_and_startup() -> None:
    store: dict[str, str] = {}
    pipeline_estimator.invalidate_cache()

    def fake_get(key: str, default: str | None = None) -> str | None:
        return store.get(key, default)

    def fake_set(key: str, val: str) -> None:
        store[key] = val

    empty_wl = {
        "audio_pending": 0,
        "new_unanalyzed": 0,
        "folder_total": 100,
        "unenriched": 0,
        "completed_total": 100,
        "uncaptured_album_candidates": 0,
    }
    no_disk_delta = {
        "disk_scanned": False,
        "disk_total_files": 0,
        "disk_new_files": 0,
        "disk_missing_files": 0,
        "disk_missing_completed": 0,
        "disk_new_album_dirs": 0,
    }
    empty_lyr = {
        "total_completed_tracks": 100,
        "instrumental_tracks": 10,
        "lyrics_pending": 0,
        "lyrics_found": 50,
        "lyrics_not_found": 40,
        "llm_pending": 0,
        "albums_eligible": 10,
        "albums_analyzed": 10,
    }

    with patch.object(pipeline_estimator, "get_app_setting", side_effect=fake_get), patch.object(
        pipeline_estimator, "set_app_setting", side_effect=fake_set
    ), patch.object(
        pipeline_estimator, "get_lyrics_library_summary", return_value=empty_lyr
    ), patch.object(
        pipeline_estimator, "scan_folder_disk_delta", return_value=no_disk_delta
    ), patch.object(
        pipeline_estimator, "get_last_analyzed_folder", return_value=r"M:\Music"
    ):
        # Caso 1: todo a 0 y letras desactivadas -> nothing_to_do True
        with patch.object(pipeline_estimator, "count_pipeline_workload", return_value=empty_wl):
            est = pipeline_estimator.build_pipeline_estimate(
                folder_path=r"M:\Music",
                preset="DEEP",
                policy="UPGRADE_QUALITY",
                include_enrichment=True,
                include_lastfm_sync=False,
                include_plex_sync=False,
                include_projections=False,
                full_constellation_sweep=False,
                include_lyrics_rag=False,
                include_lyrics_llm=False,
            )
            assert est["nothing_to_do"] is True, est
            audio_phase = next(p for p in est["phases"] if p["id"] == "audio")
            assert audio_phase["seconds"] == 0.0, audio_phase

        # Caso 2: 350 pistas en DEEP sin medir (65s startup + 350 / 0.55 = 701.4s) + Last.fm sin configurar
        wl_350 = {
            "audio_pending": 350,
            "new_unanalyzed": 350,
            "folder_total": 350,
            "unenriched": 0,
            "completed_total": 0,
            "uncaptured_album_candidates": 0,
        }
        with patch.object(pipeline_estimator, "count_pipeline_workload", return_value=wl_350), patch.object(
            pipeline_estimator, "_is_lastfm_configured", return_value=False
        ):
            est2 = pipeline_estimator.build_pipeline_estimate(
                folder_path=r"M:\Music",
                preset="DEEP",
                policy="UPGRADE_QUALITY",
                include_enrichment=False,
                include_lastfm_sync=True,
                include_plex_sync=False,
                include_projections=False,
                full_constellation_sweep=False,
                include_lyrics_rag=False,
                include_lyrics_llm=False,
            )
            audio_phase2 = next(p for p in est2["phases"] if p["id"] == "audio")
            expected_audio = round(65.0 + 350.0 / 0.55, 1)
            assert abs(audio_phase2["seconds"] - expected_audio) < 0.3, (audio_phase2, expected_audio)
            assert est2["confidence"] == "initial", est2["confidence"]
            lfm_phase = next(p for p in est2["phases"] if p["id"] == "lastfm_sync")
            assert lfm_phase["skipped_reason"] is not None, lfm_phase

        # Caso 3: 0 pistas nuevas pero barrido de constelaciones NO está en caché (sweep_pct = 10%)
        wl_28k = {
            "audio_pending": 0,
            "new_unanalyzed": 0,
            "folder_total": 28000,
            "unenriched": 0,
            "completed_total": 28000,
            "uncaptured_album_candidates": 0,
        }
        with patch.object(pipeline_estimator, "count_pipeline_workload", return_value=wl_28k), patch.object(
            pipeline_estimator,
            "_inspect_3d_cache",
            return_value={"has_tracks": True, "proj_ready": True, "constel_ready": False, "sweep_pct": 10.0},
        ):
            est3 = pipeline_estimator.build_pipeline_estimate(
                folder_path=r"M:\Music",
                preset="DEEP",
                policy="UPGRADE_QUALITY",
                include_enrichment=False,
                include_lastfm_sync=False,
                include_plex_sync=False,
                include_projections=True,
                full_constellation_sweep=True,
                include_lyrics_rag=False,
                include_lyrics_llm=False,
            )
            proj_p = next(p for p in est3["phases"] if p["id"] == "projections")
            # No debe truncarse a 3s/10s si falta el barrido de constelaciones
            assert proj_p["seconds"] > 45.0, proj_p

    pipeline_estimator.invalidate_cache()
    print("[OK] test_build_pipeline_estimate_cache_and_startup")


if __name__ == "__main__":
    test_count_pipeline_workload()
    test_rate_samples_harmonic_ema_and_thresholds()
    test_scan_folder_disk_delta_and_estimate()
    test_build_pipeline_estimate_cache_and_startup()
    print("ALL PIPELINE ESTIMATOR TESTS PASSED")
