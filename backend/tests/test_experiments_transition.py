"""Pruebas unitarias e integración para el módulo Puente Sonoro (Pestaña Experimentos)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import CLAP_EMBEDDING_DIM, MERT_EMBEDDING_DIM
from database import get_db_connection, init_db
from services.experiments_service import (
    compute_track_transition,
    find_most_dissimilar_track,
    invalidate_experiments_cache,
    search_experiment_tracks,
)
from services.neural_rag_engine import E5_EMBEDDING_DIM


def _blend_unit_blob(dim: int, alpha: float) -> bytes:
    """Genera un vector que rota suavemente de la dirección 0 hacia la dirección 1 según alpha in [0, 1]."""
    vec = np.zeros(dim, dtype=np.float32)
    theta = alpha * (np.pi / 2.0)
    vec[0] = float(np.cos(theta))
    vec[1] = float(np.sin(theta))
    vec[2] = 0.15
    vec /= float(np.linalg.norm(vec))
    return vec.tobytes()


def _seed_transition_db(db_path: Path) -> dict[str, int]:
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()

    # Creamos una progresión clara A (alpha=0.0) -> B (alpha=1.0) con puentes en 0.25, 0.50, 0.75
    # Más pistas distractoras, pistas sin MERT/letras y artistas repetidos.
    specs = [
        # (key, title, artist, album, genre, bpm, camelot, alpha, lufs, valence, has_mert, has_clap, has_e5)
        ("A", "Origin Song", "Artist Alpha", "Album A", "Ambient", 90.0, "8A", 0.00, -18.0, -0.6, True, True, True),
        ("P1", "Bridge One", "Artist Beta", "Album B", "Downtempo", 100.0, "9A", 0.25, -15.5, -0.2, True, True, True),
        ("P2", "Bridge Two", "Artist Gamma", "Album C", "Synthwave", 110.0, "10A", 0.50, -13.0, 0.1, True, True, True),
        ("P3", "Bridge Three", "Artist Delta", "Album D", "Electro", 120.0, "11A", 0.75, -10.5, 0.5, True, True, True),
        ("P2_alt", "Bridge Two Alt", "Artist Epsilon", "Album E", "Indie Electro", 111.0, "10A", 0.52, -12.8, 0.12, True, True, True),
        ("P_same_art", "Bridge Same Artist", "Artist Alpha", "Album A2", "Ambient", 108.0, "10A", 0.50, -13.0, 0.1, True, True, True),
        ("P_no_neural", "Sparse Track", "Artist Zeta", "Album Z", "Acoustic", 109.0, "", 0.50, -13.0, None, False, False, False),
        ("B", "Destination Song", "Artist Omega", "Album O", "House", 130.0, "12A", 1.00, -8.0, 0.8, True, True, True),
    ]

    ids: dict[str, int] = {}
    with get_db_connection(db_path) as conn:
        for idx, (
            key,
            title,
            artist,
            album,
            genre,
            bpm,
            camelot,
            alpha,
            lufs,
            valence,
            has_mert,
            has_clap,
            has_e5,
        ) in enumerate(specs, start=1):
            sm = {
                "duration_sec": 210.0 + idx * 5.0,
                "bpm": bpm,
                "lufs_integrated_approx": lufs,
                "dynamic_range_db": 9.0,
                "spectral_centroid_mean": 1200.0 + alpha * 1800.0,
                "spectral_flatness_mean": 0.15 + alpha * 0.2,
                "onset_strength_mean": 0.8 + alpha * 1.4,
                "onset_density_per_sec": 1.5 + alpha * 2.5,
                "harmonic_ratio": 0.75 - alpha * 0.25,
                "tonal_strength": 0.65,
                "vocal_score": 0.3 + alpha * 0.4,
            }
            m_blob = _blend_unit_blob(MERT_EMBEDDING_DIM, alpha) if has_mert else None
            c_blob = _blend_unit_blob(CLAP_EMBEDDING_DIM, alpha) if has_clap else None
            cur = conn.execute(
                """
                INSERT INTO tracks (
                    file_path, file_name, title, artist, album, genre, year,
                    camelot_code, musical_key, user_play_count, user_rating,
                    status, preset_analyzed, preset_level,
                    scalar_metrics_json, mert_embedding_blob, deep_embedding_blob,
                    analyzed_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMPLETED', 'DEEP', 3, ?, ?, ?, ?, ?);
                """,
                (
                    f"M:\\Music\\{artist}\\{title}.flac",
                    f"{title}.flac",
                    title,
                    artist,
                    album,
                    genre,
                    2020 + idx,
                    camelot,
                    "C minor",
                    idx,
                    4.0,
                    json.dumps(sm),
                    m_blob,
                    c_blob,
                    now_iso,
                    now_iso,
                ),
            )
            tid = int(cur.lastrowid)
            ids[key] = tid

            if has_e5:
                e_blob = _blend_unit_blob(E5_EMBEDDING_DIM, alpha)
                conn.execute(
                    """
                    INSERT INTO track_lyrics (
                        track_id, lyrics_status, llm_status, macro_theme_id,
                        lyric_valence, lyric_embedding_blob
                    )
                    VALUES (?, 'found', 'analyzed', 1, ?, ?);
                    """,
                    (tid, valence, e_blob),
                )
        conn.commit()
    return ids


def run_all_tests() -> None:
    invalidate_experiments_cache()
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_experiments.db"
        ids = _seed_transition_db(db_path)

        # 1. Búsqueda multi-token y par aleatorio
        hits = search_experiment_tracks(query="bridge gamma", limit=10, db_path=db_path)
        assert len(hits) == 1 and hits[0]["id"] == ids["P2"], f"Búsqueda inesperada: {hits}"

        pair = search_experiment_tracks(random_pair=True, db_path=db_path)
        assert len(pair) == 2 and pair[0]["id"] != pair[1]["id"], f"Par aleatorio inválido: {pair}"

        # 2. Transición estándar de 3 puentes en modo hybrid
        res = compute_track_transition(
            start_track_id=ids["A"],
            end_track_id=ids["B"],
            steps=3,
            mode="hybrid",
            avoid_same_artist=True,
            db_path=db_path,
        )
        assert res["requested_steps"] == 3
        assert res["actual_steps"] == 3
        assert len(res["items"]) == 5
        assert res["items"][0]["role"] == "start" and res["items"][0]["track_id"] == ids["A"]
        assert res["items"][-1]["role"] == "end" and res["items"][-1]["track_id"] == ids["B"]
        bridge_ids = [it["track_id"] for it in res["items"][1:-1]]
        assert bridge_ids[0] == ids["P1"], f"Se esperaba P1 como primer puente, obtenido: {bridge_ids}"
        assert bridge_ids[2] == ids["P3"], f"Se esperaba P3 como último puente, obtenido: {bridge_ids}"
        assert ids["P_same_art"] not in bridge_ids, "No debería elegir Artist Alpha cuando avoid_same_artist=True"
        assert res["mean_step_coherence"] > res["direct_similarity"], (
            f"La coherencia paso a paso ({res['mean_step_coherence']}) debe superar la similitud directa ({res['direct_similarity']})"
        )
        assert "MERT 1024D" in res["modalities_used"]
        assert "Letras E5" in res["modalities_used"]

        # 3. Probar los 4 modos
        for mode in ("hybrid", "neural", "dj_flow", "lyrical_mood"):
            m_res = compute_track_transition(
                start_track_id=ids["A"],
                end_track_id=ids["B"],
                steps=3,
                mode=mode,
                avoid_same_artist=True,
                db_path=db_path,
            )
            assert len(m_res["items"]) == 5, f"Fallo en modo {mode}"

        # 4. Reemplazo con excluded_track_ids
        ex_res = compute_track_transition(
            start_track_id=ids["A"],
            end_track_id=ids["B"],
            steps=3,
            mode="hybrid",
            avoid_same_artist=True,
            excluded_track_ids=[ids["P2"]],
            db_path=db_path,
        )
        ex_bridge_ids = [it["track_id"] for it in ex_res["items"][1:-1]]
        assert ids["P2"] not in ex_bridge_ids, "La pista excluida no debe aparecer"
        assert ids["P2_alt"] in ex_bridge_ids, f"Debería elegir P2_alt al excluir P2: {ex_bridge_ids}"

        # 5. Degradación limpia con pista sin embeddings neuronales/letras (P_no_neural -> B)
        sparse_res = compute_track_transition(
            start_track_id=ids["P_no_neural"],
            end_track_id=ids["B"],
            steps=2,
            mode="hybrid",
            avoid_same_artist=True,
            db_path=db_path,
        )
        assert len(sparse_res["items"]) == 4
        assert "DSP Acústico" in sparse_res["modalities_used"]

        # 6. Errores controlados
        try:
            compute_track_transition(ids["A"], ids["A"], steps=2, db_path=db_path)
            raise AssertionError("Debía fallar con ValueError cuando origen == destino")
        except ValueError:
            pass

        try:
            compute_track_transition(ids["A"], 999999, steps=2, db_path=db_path)
            raise AssertionError("Debía fallar con KeyError cuando no existe destino")
        except KeyError:
            pass

    # 7. Pruebas dedicadas para find_most_dissimilar_track con vectores verdaderamente antípodas
    with tempfile.TemporaryDirectory() as tmpdir_opp:
        opp_db = Path(tmpdir_opp) / "test_opposite.db"
        init_db(opp_db)
        now_iso = datetime.now(timezone.utc).isoformat()

        def _make_dir_blob(dim: int, x: float, y: float, z: float = 0.0) -> bytes:
            v = np.zeros(dim, dtype=np.float32)
            v[0] = x
            v[1] = y
            v[2] = z
            nrm = float(np.linalg.norm(v))
            if nrm > 0:
                v /= nrm
            return v.tobytes()

        opp_specs = [
            # (key, title, artist, bpm, camelot, x, y, z, lufs, valence, has_neural)
            ("A", "Light Origin", "Artist One", 90.0, "8A", 1.0, 0.0, 0.0, -18.0, 0.8, True),
            ("Near", "Near Track", "Artist Two", 95.0, "8A", 0.98, -0.20, 0.0, -16.5, 0.5, True),
            ("Mid", "Mid Track", "Artist Three", 110.0, "10A", 0.0, 1.0, 0.0, -12.0, 0.0, True),
            ("RunnerUp", "Runner Up Opposite", "Artist Four", 125.0, "1A", -0.6, -0.8, 0.0, -7.5, -0.5, True),
            ("Sparse", "Sparse No Neural", "Artist Five", 140.0, "", 0.0, 0.0, 0.0, -7.0, None, False),
            ("Far", "Antipode Dest", "Artist Six", 135.0, "2A", -1.0, 0.0, 0.0, -6.5, -0.9, True),
        ]
        opp_ids: dict[str, int] = {}
        with get_db_connection(opp_db) as conn:
            for idx, (k, title, artist, bpm, camelot, x, y, z, lufs, valence, has_n) in enumerate(opp_specs, 1):
                sm = {
                    "duration_sec": 200.0,
                    "bpm": bpm,
                    "lufs_integrated_approx": lufs,
                    "dynamic_range_db": 9.0,
                    "spectral_centroid_mean": 1200.0 + idx * 350.0,
                    "spectral_flatness_mean": 0.15,
                    "onset_strength_mean": 0.8 + idx * 0.25,
                    "onset_density_per_sec": 1.5 + idx * 0.4,
                    "harmonic_ratio": 0.7,
                    "tonal_strength": 0.65,
                    "vocal_score": 0.4,
                }
                mb = _make_dir_blob(MERT_EMBEDDING_DIM, x, y, z) if has_n else None
                cb = _make_dir_blob(CLAP_EMBEDDING_DIM, x, y, z) if has_n else None
                cur = conn.execute(
                    """
                    INSERT INTO tracks (
                        file_path, file_name, title, artist, album, genre, year,
                        camelot_code, musical_key, user_play_count, user_rating,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, mert_embedding_blob, deep_embedding_blob,
                        analyzed_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMPLETED', 'DEEP', 3, ?, ?, ?, ?, ?);
                    """,
                    (
                        f"M:\\Music\\{artist}\\{title}.flac",
                        f"{title}.flac",
                        title,
                        artist,
                        f"Album {k}",
                        "Test",
                        2024,
                        camelot,
                        "C minor",
                        idx,
                        4.0,
                        json.dumps(sm),
                        mb,
                        cb,
                        now_iso,
                        now_iso,
                    ),
                )
                tid = int(cur.lastrowid)
                opp_ids[k] = tid
                if valence is not None:
                    eb = _make_dir_blob(E5_EMBEDDING_DIM, x, y, z)
                    conn.execute(
                        """
                        INSERT INTO track_lyrics (
                            track_id, lyrics_status, llm_status, macro_theme_id,
                            lyric_valence, lyric_embedding_blob
                        )
                        VALUES (?, 'found', 'analyzed', 1, ?, ?);
                        """,
                        (tid, valence, eb),
                    )
            conn.commit()

        opp_a = find_most_dissimilar_track(
            track_id=opp_ids["A"],
            mode="hybrid",
            avoid_same_artist=True,
            db_path=opp_db,
        )
        assert opp_a["track"]["id"] == opp_ids["Far"], (
            f"La canción más distinta a A debe ser Far, obtenido: {opp_a['track']['id']}"
        )

        opp_far = find_most_dissimilar_track(
            track_id=opp_ids["Far"],
            mode="hybrid",
            avoid_same_artist=True,
            db_path=opp_db,
        )
        assert opp_far["track"]["id"] == opp_ids["A"], (
            f"La canción más distinta a Far debe ser A, obtenido: {opp_far['track']['id']}"
        )

        opp_a_next = find_most_dissimilar_track(
            track_id=opp_ids["A"],
            mode="hybrid",
            avoid_same_artist=True,
            excluded_track_ids=[opp_ids["Far"]],
            db_path=opp_db,
        )
        assert opp_a_next["track"]["id"] == opp_ids["RunnerUp"], (
            f"Excluyendo Far, la siguiente más distinta debe ser RunnerUp, obtenido: {opp_a_next['track']['id']}"
        )

        try:
            find_most_dissimilar_track(track_id=999999, mode="hybrid", db_path=opp_db)
            raise AssertionError("Debía fallar con KeyError para track_id inexistente")
        except KeyError:
            pass

    print("OK: todas las pruebas de Experimentos (Puente Sonoro) superadas.")


if __name__ == "__main__":
    run_all_tests()
