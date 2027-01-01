"""Pruebas de integración de la API de exportación RO (/api/export/v1/*)."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import sys
import tempfile

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import config as cfg  # noqa: E402
import database as db  # noqa: E402
from db.export_repo import get_ro_db_connection  # noqa: E402
import main as backend_main  # noqa: E402

TEST_TOKEN = "test-export-ro-token-123456"
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_TOKEN}"}


def _seed_export_fixture(db_path: Path) -> int:
    """Crea datos de prueba (pistas, letras, análisis LLM, sub-temas y álbum conceptual)."""
    db.init_db(db_path)
    with db.get_db_connection(db_path) as conn:
        # Pista 1: analizada + vinculada a álbum conceptual con historia completa
        conn.execute(
            """
            INSERT INTO tracks (
                id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                format, title, artist, album, genre, macro_genre_id, macro_genre,
                clean_subgenres_json, year, is_instrumental, status, preset_analyzed,
                preset_level, user_play_count, scalar_metrics_json, updated_at
            ) VALUES (
                1, 'G:/Musica/Album1/01.flac', '01.flac', 'G:/Musica', 32000000, 'hash_track_001',
                'flac', 'Horizonte de Sal', 'Café Nocturno', 'Ciudades de Papel', 'Rock Alternativo',
                1, 'Rock', '["Indie Rock", "Post-Punk"]', 2024, 0, 'COMPLETED', 'DEEP',
                3, 42, '{"duration_sec": 248.4, "bpm": 118.0}', '2026-12-01T10:00:00+00:00'
            );
            """
        )
        # Pista 2: analizada + misma obra conceptual (orden 2)
        conn.execute(
            """
            INSERT INTO tracks (
                id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                format, title, artist, album, genre, macro_genre_id, macro_genre,
                clean_subgenres_json, year, is_instrumental, status, preset_analyzed,
                preset_level, user_play_count, scalar_metrics_json, updated_at
            ) VALUES (
                2, 'G:/Musica/Album1/02.flac', '02.flac', 'G:/Musica', 28000000, 'hash_track_002',
                'flac', 'Cenizas del Faro', 'Café Nocturno', 'Ciudades de Papel', 'Rock Alternativo',
                1, 'Rock', '["Indie Rock"]', 2024, 0, 'COMPLETED', 'DEEP',
                3, 18, '{"duration_sec": 212.0, "bpm": 102.0}', '2026-12-20T15:30:00+00:00'
            );
            """
        )
        # Pista 3: instrumental sin fila en track_lyrics
        conn.execute(
            """
            INSERT INTO tracks (
                id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                format, title, artist, album, genre, year, is_instrumental, status,
                preset_analyzed, preset_level, user_play_count, scalar_metrics_json, updated_at
            ) VALUES (
                3, 'G:/Musica/Inst/03.flac', '03.flac', 'G:/Musica', 19000000, 'hash_track_003',
                'flac', 'Niebla Instrumental', 'Solar Drift', 'Ecos', 'Ambient', 2023,
                1, 'COMPLETED', 'FAST', 1, 5, '{"duration_sec": 180.0, "bpm": 76.0}', '2026-12-05T08:00:00+00:00'
            );
            """
        )
        conn.commit()

    db.save_track_lyrics_atomic(
        track_id=1,
        lyrics_status="synced",
        source="lrclib",
        language="es",
        is_synced=1,
        plain_lyrics="Caminamos bajo luces de sal\nrecordando las puertas abiertas",
        synced_lrc="[00:05.00] Caminamos bajo luces de sal\n[00:10.00] recordando las puertas abiertas",
        db_path=db_path,
    )
    db.save_track_lyrics_llm_atomic(
        track_id=1,
        llm_model="test-llm-12b",
        macro_theme_id=1,
        sub_topics=["memoria urbana", "desarraigo"],
        summary="Un viaje nocturno entre recuerdos y despedidas.",
        emotional_tone="melancólico",
        lyric_valence=-0.35,
        poetic_density=0.82,
        key_quote="Caminamos bajo luces de sal",
        embedding=None,
        db_path=db_path,
    )
    db.save_track_lyrics_atomic(
        track_id=2,
        lyrics_status="found",
        source="local_lrc",
        language="es",
        is_synced=0,
        plain_lyrics="El faro se apaga sobre el puerto vacío",
        synced_lrc="",
        db_path=db_path,
    )
    db.save_track_lyrics_llm_atomic(
        track_id=2,
        llm_model="test-llm-12b",
        macro_theme_id=2,
        sub_topics=["pérdida", "silencio"],
        summary="Cierre introspectivo tras la partida.",
        emotional_tone="sereno",
        lyric_valence=-0.15,
        poetic_density=0.74,
        key_quote="El faro se apaga sobre el puerto vacío",
        embedding=None,
        db_path=db_path,
    )

    with db.get_db_connection(db_path) as conn:
        conn.execute(
            "UPDATE track_lyrics SET llm_analyzed_at = '2026-12-01T10:00:00+00:00' WHERE track_id = 1;"
        )
        conn.execute(
            "UPDATE track_lyrics SET llm_analyzed_at = '2026-12-20T15:30:00+00:00' WHERE track_id = 2;"
        )
        conn.execute(
            """
            INSERT INTO lyric_topics (id, name, normalized_name, macro_theme_id, track_count)
            VALUES (10, 'Memoria Urbana', 'memoria urbana', 1, 1);
            """
        )
        conn.execute(
            """
            INSERT INTO track_lyric_topics (track_id, topic_id, confidence)
            VALUES (1, 10, 0.94);
            """
        )
        conn.commit()

    album_id = db.save_album_lyrics_llm_atomic(
        artist_norm="cafe nocturno",
        album_norm="ciudades de papel",
        artist_name="Café Nocturno",
        album_name="Ciudades de Papel",
        year=2024,
        genre="Rock Alternativo",
        llm_model="test-llm-12b",
        macro_theme_id=1,
        secondary_macro_theme_id=2,
        sub_topics=["memoria urbana", "nostalgia costera"],
        concept_summary="Un álbum conceptual sobre abandonar la ciudad natal junto al mar.",
        narrative_arc="Parte de la inquietud nocturna y culmina en la aceptación silenciosa.",
        emotional_progression="Inquietud -> melancolía -> calma",
        recurring_motifs=["sal", "faro", "luces"],
        dominant_tone="melancólico",
        album_valence=-0.25,
        cohesion_score=0.91,
        tracks_signature="sig_ciudades_v1",
        track_links=[
            {"track_id": 1, "track_order": 1, "role_in_album": "Obertura"},
            {"track_id": 2, "track_order": 2, "role_in_album": "Epílogo"},
        ],
        embedding=None,
        narrative_type="story_concept",
        full_story="La historia completa sigue a una persona que recorre su ciudad por última vez antes de zarpar.",
        story_acts=[
            {
                "act_title": "Acto I: La despedida",
                "track_range": "1",
                "summary": "El protagonista recorre las avenidas bajo la sal.",
            },
            {
                "act_title": "Acto II: El faro",
                "track_range": "2",
                "summary": "Acepta el final mientras el faro se apaga.",
            },
        ],
        db_path=db_path,
    )

    with db.get_db_connection(db_path) as conn:
        conn.execute(
            "UPDATE lyric_albums SET llm_analyzed_at = '2026-12-22T09:00:00+00:00' WHERE id = ?;",
            (album_id,),
        )
        # Álbum no analizado (pending): no debe aparecer en search ni en detail
        conn.execute(
            """
            INSERT INTO lyric_albums (artist_norm, album_norm, artist_name, album_name, llm_status)
            VALUES ('borrador', 'sin analizar', 'Borrador', 'Sin Analizar', 'pending');
            """
        )
        conn.commit()
    return int(album_id)


def test_dotenv_loader() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env_file = Path(tmp) / ".env"
        env_file.write_text(
            "\n".join(
                [
                    "# comentario",
                    "",
                    "TEST_SA_PLAIN=valor_plano",
                    "TEST_SA_QUOTED=\"valor con espacios\"",
                    "TEST_SA_SINGLE='valor_simple'",
                    "export TEST_SA_EXPORT=desde_export",
                    "TEST_SA_EXISTING=desde_archivo",
                ]
            ),
            encoding="utf-8",
        )
        keys = [
            "TEST_SA_PLAIN",
            "TEST_SA_QUOTED",
            "TEST_SA_SINGLE",
            "TEST_SA_EXPORT",
            "TEST_SA_EXISTING",
        ]
        prev = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ.pop(k, None)
            os.environ["TEST_SA_EXISTING"] = "desde_entorno"
            cfg._load_dotenv_file(env_file)
            assert os.environ["TEST_SA_PLAIN"] == "valor_plano"
            assert os.environ["TEST_SA_QUOTED"] == "valor con espacios"
            assert os.environ["TEST_SA_SINGLE"] == "valor_simple"
            assert os.environ["TEST_SA_EXPORT"] == "desde_export"
            assert os.environ["TEST_SA_EXISTING"] == "desde_entorno"
        finally:
            for k, val in prev.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val


def test_export_api_v1() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "music_library.db"
        album_id = _seed_export_fixture(db_path)

        orig_db_path = db.DB_PATH
        orig_token = os.environ.get(cfg.EXPORT_API_TOKEN_ENV)
        db.DB_PATH = db_path
        client = TestClient(backend_main.app)
        endpoints = [
            "/api/export/v1/status",
            "/api/export/v1/tracks/search",
            "/api/export/v1/tracks/1",
            "/api/export/v1/albums/search",
            f"/api/export/v1/albums/{album_id}",
        ]
        try:
            # 1) Garantía física Read-Only en SQLite
            with get_ro_db_connection(db_path) as ro_conn:
                raised_ro = False
                try:
                    ro_conn.execute("DELETE FROM tracks WHERE id = 1;")
                except sqlite3.OperationalError:
                    raised_ro = True
                assert raised_ro, "La conexión RO debe rechazar escrituras SQLite"

            # 2) Sin token configurado -> 503
            os.environ.pop(cfg.EXPORT_API_TOKEN_ENV, None)
            for ep in endpoints:
                r = client.get(ep)
                assert r.status_code == 503, f"Esperado 503 en {ep}, obtenido {r.status_code}"

            # 3) Token configurado -> 401 sin cabecera / esquema erróneo / token inválido
            os.environ[cfg.EXPORT_API_TOKEN_ENV] = TEST_TOKEN
            bad_headers_list = [
                {},
                {"Authorization": "Basic abcdef"},
                {"Authorization": "Bearer "},
                {"Authorization": "Bearer token-incorrecto"},
            ]
            for ep in endpoints:
                for hdrs in bad_headers_list:
                    r = client.get(ep, headers=hdrs)
                    assert r.status_code == 401, f"Esperado 401 en {ep} con {hdrs}, obtenido {r.status_code}"
                    assert r.headers.get("www-authenticate") == "Bearer"

            # 4) GET /status
            r_status = client.get("/api/export/v1/status", headers=AUTH_HEADERS)
            assert r_status.status_code == 200, r_status.text
            st = r_status.json()
            assert st["status"] == "ok"
            assert st["api_version"] == "v1"
            assert st["export_enabled"] is True
            assert st["read_only"] is True
            assert st["counts"]["completed_tracks"] == 3
            assert st["counts"]["tracks_with_lyrics"] == 2
            assert st["counts"]["tracks_llm_analyzed"] == 2
            assert st["counts"]["albums_llm_analyzed"] == 1

            # 5) GET /tracks/search (FTS5, acentos, filtros y paginación)
            r_fts = client.get("/api/export/v1/tracks/search?q=luces%20de%20sal", headers=AUTH_HEADERS)
            assert r_fts.status_code == 200, r_fts.text
            fts_data = r_fts.json()
            assert fts_data["total"] == 1
            t1 = fts_data["items"][0]
            assert t1["id"] == 1
            assert t1["partial_hash"] == "hash_track_001"
            assert t1["macro_theme"]
            assert t1["sub_topics"] == ["memoria urbana", "desarraigo"]
            assert t1["key_quote"] == "Caminamos bajo luces de sal"
            assert "luces de sal" in t1["lyrics_excerpt"]
            assert t1["llm_analyzed_at"] == "2026-12-01T10:00:00+00:00"

            r_acc = client.get("/api/export/v1/tracks/search?q=cafe%20nocturno", headers=AUTH_HEADERS)
            assert r_acc.status_code == 200
            assert r_acc.json()["total"] == 2

            r_since = client.get(
                "/api/export/v1/tracks/search?only_analyzed=true&updated_since=2026-12-10T00:00:00",
                headers=AUTH_HEADERS,
            )
            assert r_since.status_code == 200
            since_items = r_since.json()["items"]
            assert [it["id"] for it in since_items] == [2]

            r_page = client.get("/api/export/v1/tracks/search?limit=1&offset=1", headers=AUTH_HEADERS)
            assert r_page.status_code == 200
            assert r_page.json()["total"] == 3
            assert r_page.json()["limit"] == 1
            assert r_page.json()["offset"] == 1
            assert len(r_page.json()["items"]) == 1

            # 6) GET /tracks/{id} sin y con include_album_story
            r_t1_short = client.get("/api/export/v1/tracks/1", headers=AUTH_HEADERS)
            assert r_t1_short.status_code == 200, r_t1_short.text
            d1_short = r_t1_short.json()
            assert d1_short["partial_hash"] == "hash_track_001"
            assert d1_short["plain_lyrics"].startswith("Caminamos bajo luces de sal")
            assert d1_short["language"] == "es"
            assert d1_short["lyrics_status"] == "synced"
            assert d1_short["llm_model"] == "test-llm-12b"
            assert d1_short["llm_analyzed_at"] == "2026-12-01T10:00:00+00:00"
            assert len(d1_short["clustered_topics"]) == 1
            assert d1_short["clustered_topics"][0]["name"] == "Memoria Urbana"
            assert d1_short["album_profile"] is not None
            assert d1_short["album_profile"]["album_id"] == album_id
            assert d1_short["album_profile"]["full_story"] is None
            assert d1_short["album_profile"]["story_acts"] is None

            r_t1_story = client.get(
                "/api/export/v1/tracks/1?include_album_story=true",
                headers=AUTH_HEADERS,
            )
            assert r_t1_story.status_code == 200, r_t1_story.text
            d1_story = r_t1_story.json()
            ap = d1_story["album_profile"]
            assert ap["narrative_type"] == "story_concept"
            assert ap["tracks_signature"] == "sig_ciudades_v1"
            assert ap["llm_analyzed_at"] == "2026-12-22T09:00:00+00:00"
            assert "última vez antes de zarpar" in ap["full_story"]
            assert len(ap["story_acts"]) == 2
            assert ap["story_acts"][0]["act_title"] == "Acto I: La despedida"

            # Pista instrumental sin fila en track_lyrics -> 200 con defaults
            r_t3 = client.get("/api/export/v1/tracks/3", headers=AUTH_HEADERS)
            assert r_t3.status_code == 200
            assert r_t3.json()["lyrics_status"] == "instrumental"
            assert r_t3.json()["partial_hash"] == "hash_track_003"
            assert r_t3.json()["album_profile"] is None

            # Pista inexistente -> 404
            assert client.get("/api/export/v1/tracks/99999", headers=AUTH_HEADERS).status_code == 404

            # 7) GET /albums/search
            r_alb_s = client.get("/api/export/v1/albums/search?q=ciudades", headers=AUTH_HEADERS)
            assert r_alb_s.status_code == 200, r_alb_s.text
            alb_s = r_alb_s.json()
            assert alb_s["total"] == 1
            a0 = alb_s["items"][0]
            assert a0["id"] == album_id
            assert a0["artist_name"] == "Café Nocturno"
            assert a0["album_name"] == "Ciudades de Papel"
            assert a0["narrative_type"] == "story_concept"
            assert a0["tracks_signature"] == "sig_ciudades_v1"
            assert a0["llm_analyzed_at"] == "2026-12-22T09:00:00+00:00"

            assert (
                client.get("/api/export/v1/albums/search?narrative_type=thematic_cycle", headers=AUTH_HEADERS).json()[
                    "total"
                ]
                == 0
            )
            assert (
                client.get(
                    "/api/export/v1/albums/search?updated_since=2026-12-25T00:00:00",
                    headers=AUTH_HEADERS,
                ).json()["total"]
                == 0
            )

            # 8) GET /albums/{album_id}
            r_alb_d = client.get(f"/api/export/v1/albums/{album_id}", headers=AUTH_HEADERS)
            assert r_alb_d.status_code == 200, r_alb_d.text
            ad = r_alb_d.json()
            assert ad["tracks_signature"] == "sig_ciudades_v1"
            assert ad["llm_analyzed_at"] == "2026-12-22T09:00:00+00:00"
            assert ad["narrative_type"] == "story_concept"
            assert "última vez antes de zarpar" in ad["full_story"]
            assert len(ad["story_acts"]) == 2
            assert ad["recurring_motifs"] == ["sal", "faro", "luces"]
            assert ad["cohesion_score"] == 0.91
            assert len(ad["tracks"]) == 2
            assert ad["tracks"][0]["track_id"] == 1
            assert ad["tracks"][0]["partial_hash"] == "hash_track_001"
            assert ad["tracks"][0]["track_order"] == 1
            assert ad["tracks"][0]["role_in_album"] == "Obertura"
            assert ad["tracks"][0]["key_quote"] == "Caminamos bajo luces de sal"
            assert ad["tracks"][1]["track_id"] == 2
            assert ad["tracks"][1]["partial_hash"] == "hash_track_002"
            assert ad["tracks"][1]["role_in_album"] == "Epílogo"

            # Álbum inexistente o pending -> 404
            assert client.get("/api/export/v1/albums/99999", headers=AUTH_HEADERS).status_code == 404
            assert client.get(f"/api/export/v1/albums/{album_id + 1}", headers=AUTH_HEADERS).status_code == 404
        finally:
            db.DB_PATH = orig_db_path
            if orig_token is None:
                os.environ.pop(cfg.EXPORT_API_TOKEN_ENV, None)
            else:
                os.environ[cfg.EXPORT_API_TOKEN_ENV] = orig_token


if __name__ == "__main__":
    test_dotenv_loader()
    test_export_api_v1()
    print("OK: test_export_api.py superado.")
