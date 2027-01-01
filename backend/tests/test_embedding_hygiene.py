"""Pruebas unitarias de higiene de embeddings: dims estrictas en proyección, UPGRADE_QUALITY y E5 centrado."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import database
from database import get_canonical_folder_root, get_db_connection, get_pending_tracks_for_job, init_db
from services import chatbot_agent as agent_svc
from services import lyrics_llm_service as llm_svc
from services import projection_engine as pe


def test_projection_engine_excludes_64d_fallback_from_clap_512d() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cache_dir = tmp_path / "proj_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        fake_tracks = []
        for idx in range(3):
            fake_tracks.append(
                {
                    "id": idx + 1,
                    "file_path": f"M:\\Music\\ok_{idx}.flac",
                    "file_name": f"ok_{idx}.flac",
                    "title": f"OK {idx}",
                    "artist": "Artist A",
                    "album": "Album A",
                    "genre": "Rock",
                    "year": 2024,
                    "format": "FLAC",
                    "bitrate_kbps": 1000,
                    "sample_rate": 44100,
                    "preset_analyzed": "DEEP",
                    "preset_level": 3,
                    "scalar_metrics": {"duration_sec": 180.0, "bpm_est": 120.0},
                    "deep_embedding": [0.1] * 512,
                    "mert_embedding": [0.2] * 1024,
                }
            )
        # Pista con respaldo estadístico 64D en deep_embedding
        fake_tracks.append(
            {
                "id": 99,
                "file_path": "M:\\Music\\fallback64.flac",
                "file_name": "fallback64.flac",
                "title": "Fallback 64",
                "artist": "Artist B",
                "album": "Album B",
                "genre": "Metal",
                "year": 2024,
                "format": "FLAC",
                "bitrate_kbps": 1000,
                "sample_rate": 44100,
                "preset_analyzed": "DEEP",
                "preset_level": 3,
                "scalar_metrics": {"duration_sec": 200.0, "bpm_est": 140.0},
                "deep_embedding": [9.9] * 64,
                "mert_embedding": [0.2] * 1024,
            }
        )

        orig_sig = pe._LIBRARY_DATA_CACHE["signature"]
        orig_data = pe._LIBRARY_DATA_CACHE["data"]
        try:
            pe._LIBRARY_DATA_CACHE["signature"] = None
            pe._LIBRARY_DATA_CACHE["data"] = None
            with (
                patch.object(pe, "PROJECTION_CACHE_DIR", cache_dir),
                patch.object(pe, "get_completed_library_signature", return_value=(4, "2026-12-20T00:00:00Z", 99)),
                patch.object(pe, "fetch_all_completed_tracks", return_value=fake_tracks),
            ):
                _sig, bundle = pe._get_or_load_library_data()
        finally:
            pe._LIBRARY_DATA_CACHE["signature"] = orig_sig
            pe._LIBRARY_DATA_CACHE["data"] = orig_data

        assert bundle is not None
        assert bundle["max_emb_dim"] == 512
        assert bundle["deep_tracks_count"] == 3
        assert bundle["missing_deep_indices"] == [3]
        assert np.allclose(bundle["emb_matrix"][3], 0.0), "No debe copiar el vector 64D en la matriz CLAP 512D"
        assert bundle["mert_tracks_count"] == 4
        assert bundle["missing_mert_indices"] == []

    print("[OK] test_projection_engine_excludes_64d_fallback_from_clap_512d")


def test_upgrade_quality_detects_64d_deep_embedding_blob() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "upgrade.db"
        init_db(db_path)
        folder = get_canonical_folder_root(r"M:\Music\Test")
        now_iso = datetime.now(timezone.utc).isoformat()
        with get_db_connection(db_path) as conn:
            conn.executemany(
                """
                INSERT INTO tracks (
                    file_path, file_name, folder_root, status,
                    preset_analyzed, preset_level, mert_embedding_blob,
                    deep_embedding_blob, updated_at
                )
                VALUES (?, ?, ?, 'COMPLETED', 'DEEP', 3, ?, ?, ?);
                """,
                [
                    (f"{folder}\\ok.flac", "ok.flac", folder, b"\x01" * 4096, b"\x02" * 2048, now_iso),
                    (f"{folder}\\fb64.flac", "fb64.flac", folder, b"\x01" * 4096, b"\x03" * 256, now_iso),
                    (f"{folder}\\null_deep.flac", "null_deep.flac", folder, b"\x01" * 4096, None, now_iso),
                ],
            )
            conn.commit()

        real_get_conn = database.get_db_connection
        with patch.object(database, "get_db_connection", side_effect=lambda p=None: real_get_conn(db_path)):
            pending = get_pending_tracks_for_job(folder, 3, "UPGRADE_QUALITY")
        names = {r["file_name"] for r in pending}
        assert names == {"fb64.flac", "null_deep.flac"}, f"Inesperado: {names}"

    print("[OK] test_upgrade_quality_detects_64d_deep_embedding_blob")


def test_e5_centered_matrix_removes_anisotropy_in_chatbot() -> None:
    rng = np.random.default_rng(7)
    dim = 16
    bias = np.zeros(dim, dtype=np.float32)
    bias[0] = 5.0  # Sesgo común fuerte -> coseno bruto muy alto (~0.96)
    dir_a = np.zeros(dim, dtype=np.float32)
    dir_a[1] = 1.0
    dir_b = np.zeros(dim, dtype=np.float32)
    dir_b[2] = 1.0

    def _mk_vec(direction: np.ndarray) -> np.ndarray:
        v = bias + direction + rng.normal(0.0, 0.05, size=dim).astype(np.float32)
        return v / np.linalg.norm(v)

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "e5_centered.db"
        init_db(db_path)
        now_iso = datetime.now(timezone.utc).isoformat()
        with get_db_connection(db_path) as conn:
            for idx in range(8):
                is_a = idx < 4
                artist = "Alpha" if is_a else "Beta"
                vec = _mk_vec(dir_a if is_a else dir_b)
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, title, artist, album, genre,
                        status, preset_analyzed, preset_level, scalar_metrics_json, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'COMPLETED', 'DEEP', 3, ?, ?);
                    """,
                    (
                        idx + 1,
                        f"M:\\Music\\{idx + 1}.flac",
                        f"{idx + 1}.flac",
                        f"Track {idx + 1}",
                        artist,
                        f"Album {artist}",
                        "Rock",
                        json.dumps({"duration_sec": 180.0, "bpm_est": 120.0}),
                        now_iso,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO track_lyrics (
                        track_id, lyrics_status, plain_lyrics, llm_status, lyric_embedding_blob, fetched_at
                    )
                    VALUES (?, 'found', ?, 'analyzed', ?, ?);
                    """,
                    (idx + 1, "some lyric text", vec.astype("<f4").tobytes(), now_iso),
                )
            conn.commit()

        orig_dim = llm_svc.EMBEDDING_DIM
        try:
            llm_svc.EMBEDDING_DIM = dim
            bundle = llm_svc._get_rag_bundle(db_path=db_path)
        finally:
            llm_svc.EMBEDDING_DIM = orig_dim

        assert bundle["e5_is_centered"] is True
        # La matriz cruda conserva el sesgo (coseno bruto > 0.90 entre Alpha y Beta)
        raw_cos = float(np.dot(bundle["emb_matrix"][0], bundle["emb_matrix"][4]))
        assert raw_cos > 0.90, f"Esperaba anisotropía bruta > 0.90, obtenido {raw_cos}"

        # La matriz centrada separa claramente los dos clusters (< 0.0)
        centered_cos = float(np.dot(bundle["e5_centered_matrix"][0], bundle["e5_centered_matrix"][4]))
        assert centered_cos < -0.5, f"Esperaba coseno centrado < -0.5, obtenido {centered_cos}"

        tb = agent_svc.LibraryAgentToolbox(bundle, db_path=db_path)
        cmp_res = tb.tool_compare_library_entities({"entity_type": "artist", "entity_names": ["Alpha", "Beta"]})
        sim_val = cmp_res["pairwise_similarities"][0]["e5_lyric_similarity"]
        assert sim_val is not None and sim_val < -0.5, f"Esperaba e5_lyric_similarity < -0.5, obtenido {sim_val}"

        sim_res = tb.tool_find_similar_or_contrasting_music(
            {
                "seed_track_ids": [1],
                "similarity_dimension": "lyrics",
                "exclude_seed_artists": False,
                "limit": 8,
            }
        )
        top_artists = [t["artist"] for t in sim_res["tracks"][:3]]
        assert top_artists == ["Alpha", "Alpha", "Alpha"], f"Ranking inesperado: {top_artists}"

    print("[OK] test_e5_centered_matrix_removes_anisotropy_in_chatbot")


if __name__ == "__main__":
    test_projection_engine_excludes_64d_fallback_from_clap_512d()
    test_upgrade_quality_detects_64d_deep_embedding_blob()
    test_e5_centered_matrix_removes_anisotropy_in_chatbot()
    print("OK: all embedding hygiene tests passed!")
