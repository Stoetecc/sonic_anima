"""Pruebas de integración del sistema completo de letras, LLM, clustering, overlay 3D y RAG."""

import asyncio
import json
import re
import sqlite3
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import (  # noqa: E402
    assign_single_track_to_existing_topics,
    clear_lyrics_database,
    fetch_lyric_albums,
    fetch_lyric_topics,
    fetch_lyrics_macro_themes_stats,
    fetch_lyrics_overlay_map,
    fetch_topic_scope_info,
    fetch_track_lyrics_detail,
    get_db_connection,
    get_lyrics_library_summary,
    init_db,
    save_album_genre_taxonomy_atomic,
    save_album_lyrics_llm_atomic,
    save_track_lyrics_atomic,
    save_track_lyrics_batch,
    save_track_lyrics_llm_atomic,
    save_track_lyrics_llm_batch,
    search_lyrics_database_tracks,
    sync_instrumental_tracks_to_lyrics,
)
import services.chatbot_agent as agent_svc  # noqa: E402
import services.lyrics_llm_service as llm_svc  # noqa: E402
import services.lyrics_service as lyr_svc  # noqa: E402
import services.neural_rag_engine as neural_rag  # noqa: E402
from services.chatbot_agent import LibraryAgentToolbox  # noqa: E402
from services.lyrics_llm_service import (  # noqa: E402
    LyricsLLMOrchestrator,
    _build_extraction_messages,
    _get_rag_bundle,
    compute_lyric_embedding,
    query_lyrics_chatbot,
    rebuild_topic_clusters,
)
from services.lyrics_service import (  # noqa: E402
    LyricsCaptureOrchestrator,
    _AsyncRateLimiter,
    _classify_extracted_lyrics_text,
    clean_artist_title,
    detect_lyrics_language,
    extract_local_lyrics,
    fetch_lrclib_lyrics,
    has_lrc_timestamps,
    is_explicit_instrumental_metadata,
    is_searchable_artist_title,
    parse_lrc_to_plain,
)
import main as backend_main  # noqa: E402
import services.projection_engine as pe  # noqa: E402


def _seed_sample_tracks(db_path: Path) -> None:
    init_db(db_path)
    tracks = [
        (
            1,
            "E:/Test/track1.flac",
            "Aurora Synth",
            "Midnight Tears",
            "Nightfall",
            "Synthpop",
            2022,
            0,
            "C minor",
            0,
            '{"bpm": 128.0, "rms_energy_mean": 0.22, "duration_sec": 210.0, "tonal_mode": 0}',
        ),
        (
            2,
            "E:/Test/track2.mp3",
            "Frente Urbano",
            "Cadenas Rotas",
            "Calle",
            "Punk Rock",
            2020,
            0,
            "E minor",
            0,
            '{"bpm": 152.0, "rms_energy_mean": 0.31, "duration_sec": 185.0, "tonal_mode": 0}',
        ),
        (
            3,
            "E:/Test/track3.flac",
            "Solar Winds",
            "Ambient Drift",
            "Deep Space",
            "Ambient",
            2023,
            1,
            "D major",
            0,
            '{"bpm": 72.0, "rms_energy_mean": 0.06, "duration_sec": 340.0, "tonal_mode": 1}',
        ),
    ]
    with get_db_connection(db_path) as conn:
        for t in tracks:
            conn.execute(
                """
                INSERT INTO tracks (
                    id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                    format, title, artist, album, genre, year,
                    is_instrumental, musical_key, is_live,
                    status, preset_analyzed, preset_level,
                    scalar_metrics_json, stats_metrics_json, external_metadata_json,
                    analyzed_at, updated_at
                ) VALUES (
                    ?, ?, 'f.flac', 'E:/Test', 1024, ?,
                    'FLAC', ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    'COMPLETED', 'NORMAL', 2,
                    ?, '{}', '{}',
                    '2026-11-14T12:00:00Z', '2026-11-14T12:00:00Z'
                );
                """,
                (
                    t[0], t[1], f"h_{t[0]}", t[3], t[2], t[4], t[5], t[6],
                    t[7], t[8], t[9], t[10],
                ),
            )
        conn.commit()


def test_end_to_end_lyrics_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "test_lyrics.db"
        _seed_sample_tracks(db_path)

        # 1. Extracción de .lrc local y detección de idioma
        audio_stub = tmp / "song_demo.flac"
        audio_stub.write_bytes(b"stub")
        lrc_file = tmp / "song_demo.lrc"
        lrc_file.write_text(
            "[00:04.50]En la ciudad de noche pienso en ti\n"
            "[00:09.10]Llorando bajo la lluvia sin dormir\n"
            "[00:14.00]El recuerdo y el adiós duelen aquí\n",
            encoding="utf-8",
        )
        local = extract_local_lyrics(audio_stub)
        assert local["found"] is True
        assert local["lyrics_status"] == "synced"
        assert local["source"] == "local_lrc"
        assert local["language"] == "es"
        assert has_lrc_timestamps(local["synced_lrc"])
        assert "En la ciudad" in parse_lrc_to_plain(local["synced_lrc"])

        # 2. Instrumental DSP auto-sync + guardado atómico de letras
        marked = sync_instrumental_tracks_to_lyrics(db_path=db_path)
        assert marked == 1

        lyric1 = (
            "Alone tonight crying over broken dreams and heartbreak\n"
            "Tears fall in empty silence missing your goodbye forever\n"
            "Walking down lonely streets with this cold pain in my heart\n"
        )
        lyric2 = (
            "Pueblo en lucha contra el sistema y la injusticia\n"
            "Rompemos las cadenas, protesta y rebeldía en las calles\n"
            "No nos callarán las mentiras del poder ni la guerra\n"
        )
        assert detect_lyrics_language(lyric1) == "en"
        assert detect_lyrics_language(lyric2) == "es"

        save_track_lyrics_atomic(
            track_id=1,
            lyrics_status="synced",
            source="lrclib",
            language="en",
            is_synced=1,
            plain_lyrics=lyric1,
            synced_lrc="[00:05.00]Alone tonight crying over broken dreams and heartbreak\n[00:10.00]Tears fall in empty silence missing your goodbye forever",
            db_path=db_path,
        )
        save_track_lyrics_atomic(
            track_id=2,
            lyrics_status="found",
            source="local_txt",
            language="es",
            is_synced=0,
            plain_lyrics=lyric2,
            db_path=db_path,
        )

        # 3. Análisis LLM simulado + embedding neural E5 768D + guardado atómico
        e1 = compute_lyric_embedding("Desamor nocturno y tristeza tras una ruptura " + lyric1)
        e2 = compute_lyric_embedding("Rebeldía protesta social contra el sistema y cadenas rotas " + lyric2)
        assert e1.shape == (768,)
        assert abs(float(np.linalg.norm(e1)) - 1.0) < 1e-4

        save_track_lyrics_llm_atomic(
            track_id=1,
            llm_model="qwen/qwen3.5-9b",
            macro_theme_id=2,
            sub_topics=["Desamor Nocturno", "Ruptura Afectiva"],
            summary="Canción de desamor nocturno y tristeza tras una separación.",
            emotional_tone="Melancólico",
            lyric_valence=-0.65,
            poetic_density=0.72,
            key_quote="Tears fall in empty silence missing your goodbye",
            embedding=e1,
            db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=2,
            llm_model="qwen/qwen3.5-9b",
            macro_theme_id=3,
            sub_topics=["Protesta Social", "Rebeldía y Protesta"],
            summary="Himno de protesta social y lucha contra las cadenas del sistema.",
            emotional_tone="Combativo",
            lyric_valence=-0.30,
            poetic_density=0.68,
            key_quote="Rompemos las cadenas en la calle",
            embedding=e2,
            db_path=db_path,
        )

        # 4. Clustering Map-Reduce de sub-temas + FTS5 + Stats
        n_clusters = rebuild_topic_clusters(db_path=db_path)
        assert n_clusters >= 2

        summary = get_lyrics_library_summary(db_path=db_path)
        assert summary["total_completed_tracks"] == 3
        assert summary["instrumental_tracks"] == 1
        assert summary["lyrics_found"] == 2
        assert summary["lyrics_synced"] == 1
        assert summary["llm_analyzed"] == 2

        macros = fetch_lyrics_macro_themes_stats(db_path=db_path)
        assert len(macros) == 19
        topics = fetch_lyric_topics(db_path=db_path)
        assert len(topics) >= 2

        search_res = search_lyrics_database_tracks(query="cadenas", db_path=db_path)
        assert search_res["total"] >= 1
        assert search_res["items"][0]["id"] == 2

        det1 = fetch_track_lyrics_detail(1, db_path=db_path)
        assert det1 is not None and det1["is_synced"] is True
        assert det1["macro_theme_id"] == 2

        # 5. Exigencia estricta de servidor LLM (sin fallback heurístico) + Chatbot Agéntico Tool-Calling
        try:
            query_lyrics_chatbot(
                query="canciones de desamor con más de 120 bpm",
                backend="heuristic",
                db_path=db_path,
            )
            raise AssertionError("Debió rechazar backend='heuristic'")
        except RuntimeError:
            pass

        orig_resolve = llm_svc._resolve_backend_and_model_with_url
        orig_call_tools = agent_svc._call_llm_with_tools_sync
        try:
            llm_svc._resolve_backend_and_model_with_url = lambda *a, **kw: ("ollama", "qwen/qwen3.5-9b", "http://127.0.0.1:1234/v1")

            def _mock_tool_chat(messages, base_url, model_name, tools, max_tokens, num_ctx, client):
                if len(messages) <= 2:
                    return (
                        "",
                        [
                            {
                                "id": "tc_1",
                                "type": "function",
                                "function": {
                                    "name": "search_tracks_hybrid",
                                    "arguments": json.dumps({"lyric_query": "desamor tristeza", "bpm_range": [120, 220]}),
                                },
                            }
                        ],
                        "tool_calls",
                    )
                return ("Coincide **Midnight Tears** de Aurora Synth (128 BPM).", [], "stop")

            agent_svc._call_llm_with_tools_sync = _mock_tool_chat
            rag = query_lyrics_chatbot(
                query="canciones de desamor con más de 120 bpm",
                backend="ollama",
                db_path=db_path,
            )
            assert len(rag["matched_track_ids"]) >= 1
            assert rag["matched_track_ids"][0] == 1
            assert rag["detected_filters"].get("bpm_range") == [120.0, 220.0]
        finally:
            llm_svc._resolve_backend_and_model_with_url = orig_resolve
            agent_svc._call_llm_with_tools_sync = orig_call_tools

        # 6. Overlay no destructivo de proyección 3D (sin romper caché espacial)
        overlay = fetch_lyrics_overlay_map(db_path=db_path)
        assert overlay[1]["lyric_macro_theme_id"] == 2
        assert overlay[2]["lyric_macro_theme_id"] == 3

        orig_sig_fn = pe.get_lyrics_overlay_signature
        orig_map_fn = pe.fetch_lyrics_overlay_map
        try:
            pe.get_lyrics_overlay_signature = lambda: (3, 2, "t1", "t2")
            pe.fetch_lyrics_overlay_map = lambda: overlay
            mock_lib = {
                "n_tracks": 2,
                "ordered_metrics": ["bpm", "rms_energy_mean"],
                "visual_metrics": ["bpm", "rms_energy_mean"],
                "spatial_metrics": ["bpm", "rms_energy_mean"],
                "feature_matrix": np.array([[128.0, 0.22], [152.0, 0.31]], dtype=np.float64),
                "spatial_feature_matrix": np.array([[128.0, 0.22], [152.0, 0.31]], dtype=np.float64),
                "base_nodes": [
                    {"id": 1, "is_instrumental": 0, "metrics": {"bpm": 128.0}},
                    {"id": 2, "is_instrumental": 0, "metrics": {"bpm": 152.0}},
                ],
            }
            pe._apply_lyrics_overlay_to_bundle(mock_lib)
            assert "lyric_valence" in mock_lib["ordered_metrics"]
            assert "poetic_density" in mock_lib["visual_metrics"]
            assert "lyric_valence" not in mock_lib["spatial_metrics"]
            assert mock_lib["base_nodes"][0]["lyric_macro_theme_id"] == 2
            assert mock_lib["feature_matrix"].shape == (2, 4)
        finally:
            pe.get_lyrics_overlay_signature = orig_sig_fn
            pe.fetch_lyrics_overlay_map = orig_map_fn


def test_capture_single_track_and_fastapi_routes() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "test_api_lyrics.db"
        _seed_sample_tracks(db_path)
        sync_instrumental_tracks_to_lyrics(db_path=db_path)

        # Pista 4 con compañero .lrc local para validar capture_single_track y parsing de scalar_metrics_json
        audio4 = tmp / "track4_demo.flac"
        audio4.write_bytes(b"stub")
        (tmp / "track4_demo.lrc").write_text(
            "[00:02.00]Caminando solo en la noche gris\n"
            "[00:06.50]Buscando razones para seguir aquí\n",
            encoding="utf-8",
        )
        with get_db_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO tracks (
                    id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                    format, title, artist, album, genre, year,
                    is_instrumental, musical_key, is_live,
                    status, preset_analyzed, preset_level,
                    scalar_metrics_json, stats_metrics_json, external_metadata_json,
                    analyzed_at, updated_at
                ) VALUES (
                    4, ?, 'track4_demo.flac', ?, 2048, 'h_4',
                    'FLAC', 'Noche Gris', 'Luz Nocturna', 'Sombras', 'Indie', 2024,
                    0, 'A minor', 0,
                    'COMPLETED', 'NORMAL', 2,
                    '{"bpm": 110.0, "rms_energy_mean": 0.14, "duration_sec": 195.0, "tonal_mode": 0}',
                    '{}', '{}',
                    '2026-11-14T12:00:00Z', '2026-11-14T12:00:00Z'
                );
                """,
                (str(audio4), str(tmp)),
            )
            conn.commit()

        orch = LyricsCaptureOrchestrator(db_path=db_path)
        single_res = asyncio.run(orch.capture_single_track(4, use_lrclib=False))
        assert single_res["found"] is True
        assert single_res["source"] == "local_lrc"
        det4 = fetch_track_lyrics_detail(4, db_path=db_path)
        assert det4 is not None and det4["is_synced"] is True

        # Sembrar letras analizadas para las rutas de overview, búsqueda y RAG HTTP
        lyric1 = (
            "Alone tonight crying over broken dreams and heartbreak\n"
            "Tears fall in empty silence missing your goodbye forever\n"
        )
        save_track_lyrics_atomic(
            track_id=1,
            lyrics_status="synced",
            source="lrclib",
            language="en",
            is_synced=1,
            plain_lyrics=lyric1,
            synced_lrc="[00:05.00]Alone tonight crying over broken dreams and heartbreak\n",
            reset_llm=True,
            db_path=db_path,
        )
        emb1 = compute_lyric_embedding(f"Desamor tristeza {lyric1}")
        save_track_lyrics_llm_atomic(
            track_id=1,
            llm_model="qwen/qwen3.5-9b",
            macro_theme_id=2,
            sub_topics=["Desamor Nocturno"],
            summary="Ruptura nocturna con recuerdos rotos.",
            emotional_tone="Melancólico",
            lyric_valence=-0.65,
            poetic_density=0.72,
            key_quote="Alone tonight crying over broken dreams",
            embedding=emb1,
            db_path=db_path,
        )
        rebuild_topic_clusters(db_path=db_path)

        # Monkeypatch temporal de dependencias de backend_main hacia la BD aislada
        originals = {
            "get_lyrics_settings": backend_main.get_lyrics_settings,
            "probe_ollama_server": backend_main.probe_ollama_server,
            "get_lyrics_library_summary": backend_main.get_lyrics_library_summary,
            "fetch_lyrics_macro_themes_stats": backend_main.fetch_lyrics_macro_themes_stats,
            "fetch_lyric_topics": backend_main.fetch_lyric_topics,
            "search_lyrics_database_tracks": backend_main.search_lyrics_database_tracks,
            "fetch_track_lyrics_detail": backend_main.fetch_track_lyrics_detail,
            "rebuild_topic_clusters": backend_main.rebuild_topic_clusters,
            "clear_lyrics_database": backend_main.clear_lyrics_database,
            "query_lyrics_chatbot": backend_main.query_lyrics_chatbot,
            "orch_db_path": backend_main.lyrics_orchestrator.db_path,
            "llm_resolve": llm_svc._resolve_backend_and_model_with_url,
            "agent_call": agent_svc._call_llm_with_tools_sync,
        }
        try:
            llm_svc._resolve_backend_and_model_with_url = lambda *a, **kw: ("ollama", "qwen/qwen3.5-9b", "http://127.0.0.1:1234/v1")

            def _mock_route_agent(messages, base_url, model_name, tools, max_tokens, num_ctx, client):
                if len(messages) <= 2:
                    return (
                        "",
                        [{"id": "tc_api", "type": "function", "function": {"name": "search_tracks_hybrid", "arguments": json.dumps({"lyric_query": "heartbreak tears"})}}],
                        "tool_calls",
                    )
                return ("La pista **Midnight Tears** aborda heartbreak tears.", [], "stop")

            agent_svc._call_llm_with_tools_sync = _mock_route_agent
            backend_main.get_lyrics_settings = lambda: {
                "llm_backend": "ollama",
                "ollama_base_url": "http://localhost:1234/v1",
                "ollama_model": "qwen/qwen3.5-9b",
            }
            backend_main.probe_ollama_server = lambda *a, **kw: (True, ["qwen/qwen3.5-9b"])
            backend_main.get_lyrics_library_summary = lambda: get_lyrics_library_summary(db_path=db_path)
            backend_main.fetch_lyrics_macro_themes_stats = lambda: fetch_lyrics_macro_themes_stats(db_path=db_path)
            backend_main.fetch_lyric_topics = lambda macro_theme_id=None, limit=120: fetch_lyric_topics(
                macro_theme_id=macro_theme_id,
                limit=limit,
                db_path=db_path,
            )
            backend_main.search_lyrics_database_tracks = lambda **kw: search_lyrics_database_tracks(
                **kw,
                db_path=db_path,
            )
            backend_main.fetch_track_lyrics_detail = lambda track_id: fetch_track_lyrics_detail(
                track_id,
                db_path=db_path,
            )
            backend_main.rebuild_topic_clusters = lambda: rebuild_topic_clusters(db_path=db_path)
            backend_main.clear_lyrics_database = lambda target="all": clear_lyrics_database(
                target=target,
                db_path=db_path,
            )
            backend_main.query_lyrics_chatbot = lambda q, h, b, m, k, mt, ag, **kw: query_lyrics_chatbot(
                query=q,
                history=h,
                backend="ollama",
                model_name=m,
                top_k=k,
                macro_theme_id=mt,
                active_galaxy_track_ids=ag,
                db_path=db_path,
            )
            backend_main.lyrics_orchestrator.db_path = db_path

            client = TestClient(backend_main.app)

            r_settings = client.get("/api/settings/lyrics")
            assert r_settings.status_code == 200, r_settings.text
            assert r_settings.json()["llm_backend"] == "ollama"

            r_summary = client.get("/api/lyrics/summary")
            assert r_summary.status_code == 200, r_summary.text
            assert r_summary.json()["total_completed_tracks"] == 4

            r_cap_st = client.get("/api/lyrics/capture/status")
            assert r_cap_st.status_code == 200
            assert "is_running" in r_cap_st.json()

            r_llm_st = client.get("/api/lyrics/llm/status")
            assert r_llm_st.status_code == 200
            assert "is_running" in r_llm_st.json()

            r_over = client.get("/api/lyrics/database/overview")
            assert r_over.status_code == 200, r_over.text
            assert len(r_over.json()["macro_themes"]) == 19

            r_search = client.get("/api/lyrics/database/search", params={"q": "heartbreak"})
            assert r_search.status_code == 200, r_search.text
            assert r_search.json()["total"] >= 1
            assert r_search.json()["items"][0]["id"] == 1

            r_track = client.get("/api/tracks/1/lyrics")
            assert r_track.status_code == 200, r_track.text
            assert r_track.json()["is_synced"] is True

            r_missing = client.get("/api/tracks/999999/lyrics")
            assert r_missing.status_code == 404

            r_cap_single = client.post("/api/tracks/4/lyrics/capture")
            assert r_cap_single.status_code == 200, r_cap_single.text
            assert r_cap_single.json()["source"] == "local_lrc"

            r_rebuild = client.post("/api/lyrics/topics/rebuild")
            assert r_rebuild.status_code == 200, r_rebuild.text
            assert r_rebuild.json()["status"] == "ok"

            r_chat = client.post(
                "/api/lyrics/chat",
                json={"query": "heartbreak tears", "backend": "ollama", "top_k": 5},
            )
            assert r_chat.status_code == 200, r_chat.text
            chat_json = r_chat.json()
            assert len(chat_json["answer"]) > 10
            assert 1 in chat_json["matched_track_ids"]

            r_clear = client.delete(
                "/api/lyrics/database?target=tracks_llm",
                headers={"X-Confirm-Destructive": "true"},
            )
            assert r_clear.status_code == 200, r_clear.text
            assert r_clear.json()["lyrics_found"] >= 1
            assert r_clear.json()["llm_analyzed"] == 0
        finally:
            llm_svc._resolve_backend_and_model_with_url = originals["llm_resolve"]
            agent_svc._call_llm_with_tools_sync = originals["agent_call"]
            backend_main.get_lyrics_settings = originals["get_lyrics_settings"]
            backend_main.probe_ollama_server = originals["probe_ollama_server"]
            backend_main.get_lyrics_library_summary = originals["get_lyrics_library_summary"]
            backend_main.fetch_lyrics_macro_themes_stats = originals["fetch_lyrics_macro_themes_stats"]
            backend_main.fetch_lyric_topics = originals["fetch_lyric_topics"]
            backend_main.search_lyrics_database_tracks = originals["search_lyrics_database_tracks"]
            backend_main.fetch_track_lyrics_detail = originals["fetch_track_lyrics_detail"]
            backend_main.rebuild_topic_clusters = originals["rebuild_topic_clusters"]
            backend_main.clear_lyrics_database = originals["clear_lyrics_database"]
            backend_main.query_lyrics_chatbot = originals["query_lyrics_chatbot"]
            backend_main.lyrics_orchestrator.db_path = originals["orch_db_path"]


def test_lyrics_optimizations() -> None:
    """Valida batching SQLite, filtro/caché de LRCLIB, deduplicación LLM, asignación incremental y RAG cacheado."""
    # 1. Validar filtro de metadatos y preservación completa del prompt (sin reducción de tokens)
    assert is_searchable_artist_title("Unknown Artist", "Track 01") is False
    assert is_searchable_artist_title("Aurora Synth", "Track 05") is False
    assert is_searchable_artist_title("Aurora Synth", "Midnight Tears") is True

    repeated_chorus = ("We burn bright in the neon night tonight\n" * 6).strip()
    msgs = _build_extraction_messages("Neon", "Synth", "Pop", repeated_chorus)
    assert msgs[1]["content"].count("We burn bright in the neon night tonight") == 6

    # 2. Validar fetch_lrclib_lyrics evita segundo /api/get redundante cuando artist/title limpios no cambian
    class _FakeResp:
        def __init__(self, status_code: int, payload: object) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> object:
            return self._payload

    class _FakeHttpClient:
        def __init__(self) -> None:
            self.calls = []

        async def get(self, url: str, params: dict | None = None) -> _FakeResp:
            self.calls.append((url, dict(params or {})))
            if url.endswith("/get"):
                return _FakeResp(404, {})
            return _FakeResp(
                200,
                [
                    {
                        "artistName": "Aurora Synth",
                        "trackName": "Midnight Tears",
                        "duration": 210,
                        "plainLyrics": "Alone tonight crying over broken dreams and heartbreak forever\nTears fall in silence",
                        "syncedLyrics": "",
                    }
                ],
            )

    fake_client = _FakeHttpClient()
    lrclib_res = asyncio.run(
        fetch_lrclib_lyrics(
            fake_client,  # type: ignore[arg-type]
            _AsyncRateLimiter(0.05),
            "Aurora Synth",
            "Midnight Tears",
            "Nightfall Deluxe",
            210.0,
        )
    )
    assert lrclib_res["found"] is True
    assert len(fake_client.calls) == 2
    assert fake_client.calls[0][0].endswith("/get")
    assert fake_client.calls[1][0].endswith("/search")

    # 2b. Validar rechazo de homónimos/subcadenas, álbum incompatible y duración incompatible en LRCLIB /search
    class _FakeTrapHttpClient:
        def __init__(self) -> None:
            self.calls = []

        async def get(self, url: str, params: dict | None = None) -> _FakeResp:
            self.calls.append((url, dict(params or {})))
            if url.endswith("/get"):
                return _FakeResp(404, {})
            return _FakeResp(
                200,
                [
                    {
                        "artistName": "Boris Moiseev",
                        "trackName": "Golubaya luna (Голубая луна)",
                        "albumName": "Zolotaya seriya (Золотая серия)",
                        "duration": 286.0,
                        "plainLyrics": "Слышал я одну легенду\nО двух братьях пересказ",
                        "syncedLyrics": "[00:14.45] Слышал я одну легенду\n[00:18.28] О двух братьях пересказ",
                    },
                    {
                        "artistName": "Boris",
                        "trackName": "Luna",
                        "albumName": "Wrong Album",
                        "duration": 461.0,
                        "plainLyrics": "Wrong album candidate lyrics that should not match",
                        "syncedLyrics": "[00:10.00] Wrong album candidate lyrics\n[00:20.00] Should be ignored",
                    },
                ],
            )

    trap_client = _FakeTrapHttpClient()
    trap_res = asyncio.run(
        fetch_lrclib_lyrics(
            trap_client,  # type: ignore[arg-type]
            _AsyncRateLimiter(0.05),
            "Boris",
            "Luna",
            '"hello there"',
            461.5,
        )
    )
    assert trap_res["found"] is False
    assert trap_client.calls[-1][1].get("album_name") == "hello there"

    # 2c. Validar que homóglifos cirílicos aislados (е = \u0435) no disparen idioma 'ru'
    en_homoglyph = (
        "Tonight I walk alon\u0435 in th\u0435 dark with my broken heart\n"
        "You know that I lov\u0435 you and I never forget your nam\u0435\n"
    )
    es_homoglyph = (
        "Cuando camin\u0435 por la ciudad en la noch\u0435 sin tu amor\n"
        "Solo quier\u0435 saber por qu\u0435 te fuiste para siempr\u0435\n"
    )
    assert detect_lyrics_language(en_homoglyph) == "en"
    assert detect_lyrics_language(es_homoglyph) == "es"

    # 2d. Validar limpieza de '(YYYY Remaster)' y filtros de instrumentales/marcadores falsos
    assert clean_artist_title("Slice The Cake", "The Holy Mountain (2023 Remaster)")[1] == "The Holy Mountain"
    assert is_explicit_instrumental_metadata("Divinations (Score)", "Crack the Skye") is True
    assert is_explicit_instrumental_metadata("Post Office", "The Mixgrape Instrumentals") is True
    assert is_explicit_instrumental_metadata(
        "The Sound of Glaciers Moving (Isolated Vocals)",
        "Nostalgia (Instrumentals and Extras)",
    ) is False
    assert _classify_extracted_lyrics_text(
        "This song is instrumental",
        "Black Paper Planes",
        "Long Distance Calling",
    ) == "instrumental"
    assert _classify_extracted_lyrics_text(
        "[music: Webster, O'Brien]",
        "From Skin to Liquid",
        "Cannibal Corpse",
    ) == "invalid"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "test_opt_lyrics.db"
        _seed_sample_tracks(db_path)

        # Añadir pistas adicionales: 4 (local .lrc), 5 (duplicado de track 1), 6 (metadatos inválidos)
        audio4 = tmp / "song4.flac"
        audio4.write_bytes(b"stub")
        audio5 = tmp / "track5.flac"
        audio5.write_bytes(b"stub")
        audio6 = tmp / "track6.mp3"
        audio6.write_bytes(b"stub")
        (tmp / "song4.lrc").write_text(
            "[00:01.00]Estrellas en el cielo y viento sobre el mar infinito\n"
            "[00:05.00]Noche tranquila bajo la luna brillante\n",
            encoding="utf-8",
        )
        with get_db_connection(db_path) as conn:
            extra_tracks = [
                (4, str(audio4), "Estrellas", "Cosmos Band", "Galaxia", "Dream Pop", 2024, 0, '{"bpm": 96.0, "duration_sec": 200.0, "vocal_score": 0.72}'),
                (5, str(audio5), "Midnight Tears", "Aurora Synth", "Greatest Hits", "Synthpop", 2024, 0, '{"bpm": 128.0, "duration_sec": 210.0, "vocal_score": 0.85}'),
                (6, str(audio6), "Track 01", "Unknown Artist", "", "", 2020, 0, '{"bpm": 120.0, "duration_sec": 180.0, "vocal_score": 0.65}'),
            ]
            for tid, fp, title, artist, album, genre, year, inst, sm in extra_tracks:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 'f.flac', ?, 1024, ?,
                        'FLAC', ?, ?, ?, ?, ?,
                        ?, 'C minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        ?, '{}', '{}',
                        '2026-11-14T12:00:00Z', '2026-11-14T12:00:00Z'
                    );
                    """,
                    (tid, fp, str(tmp), f"h_{tid}", title, artist, album, genre, year, inst, sm),
                )
            conn.commit()

        # 3. Validar captura en 2 fases con batching + caché en memoria LRCLIB + skip metadatos inválidos
        remote_calls = []

        async def _fake_fetch_lrclib(client, limiter, artist, title, album="", duration_sec=0.0):
            remote_calls.append((artist, title))
            if artist == "Aurora Synth" and title == "Midnight Tears":
                return {
                    "found": True,
                    "lyrics_status": "found",
                    "source": "lrclib",
                    "is_synced": 0,
                    "synced_lrc": "",
                    "plain_lyrics": (
                        "Alone tonight crying over broken dreams and heartbreak\n"
                        "Tears fall in empty silence missing your goodbye forever\n"
                    ),
                    "language": "en",
                }
            return {"found": False}

        orig_fetch_lrclib = lyr_svc.fetch_lrclib_lyrics
        try:
            lyr_svc.fetch_lrclib_lyrics = _fake_fetch_lrclib
            cap_orch = LyricsCaptureOrchestrator(db_path=db_path)
            asyncio.run(
                cap_orch._run_async(
                    limit=50,
                    use_lrclib=True,
                    include_not_found=False,
                    include_instrumental=False,
                    force=False,
                    track_ids=None,
                )
            )
            st_cap = cap_orch.get_status()
            assert st_cap["found"] == 3  # track 1, track 4 (local .lrc), track 5 (caché de track 1)
            assert st_cap["not_found"] == 2  # track 2 (mock sin letra) y track 6 (omitido sin red)
            assert st_cap["queries_completed"] > 0
            assert st_cap["avg_query_seconds"] is not None and st_cap["avg_query_seconds"] > 0
            assert st_cap["eta_seconds"] == 0.0
            assert st_cap["elapsed_seconds"] >= 0.0
            # Track 1 y Track 5 comparten (Aurora Synth, Midnight Tears, 210s): solo 1 llamada remota para ambos,
            # y Track 6 ("Unknown Artist" - "Track 01") no debió consultar LRCLIB.
            assert remote_calls.count(("Aurora Synth", "Midnight Tears")) == 1
            assert ("Unknown Artist", "Track 01") not in remote_calls
        finally:
            lyr_svc.fetch_lrclib_lyrics = orig_fetch_lrclib

        # 4. Validar save_track_lyrics_batch y save_track_lyrics_llm_batch directamente
        save_track_lyrics_batch(
            [
                {
                    "track_id": 2,
                    "title": "Cadenas Rotas",
                    "artist": "Frente Urbano",
                    "lyrics_status": "found",
                    "source": "local_txt",
                    "language": "es",
                    "is_synced": 0,
                    "plain_lyrics": "Pueblo en lucha contra el sistema y la injusticia\nRompemos las cadenas en la calle\n",
                    "reset_llm": True,
                }
            ],
            db_path=db_path,
        )
        sum_after_batch = get_lyrics_library_summary(db_path=db_path)
        assert sum_after_batch["lyrics_found"] == 4

        # 5. Validar deduplicación por hash de letra en LyricsLLMOrchestrator (tracks 1 y 5 tienen misma letra)
        llm_calls = []
        orig_resolve = llm_svc._resolve_backend_and_model_with_url
        orig_ollama = llm_svc._call_ollama_chat
        try:
            llm_svc._resolve_backend_and_model_with_url = lambda *a, **kw: ("ollama", "mock-qwen", "http://127.0.0.1:11434")

            def _fake_ollama(messages, base_url, model_name, expect_json=True, max_tokens=380, client=None, meta=None):
                llm_calls.append((client is not None, messages[1]["content"][:60]))
                return json.dumps(
                    {
                        "macro_theme_id": 2,
                        "sub_topics": ["Desamor Nocturno", "Soledad Urbana"],
                        "summary": "Canción melancólica sobre la ruptura y el silencio.",
                        "emotional_tone": "Melancólico",
                        "lyric_valence": -0.65,
                        "poetic_density": 0.72,
                        "key_quote": "Tears fall in empty silence missing your goodbye",
                    }
                )

            llm_svc._call_ollama_chat = _fake_ollama
            llm_orch = LyricsLLMOrchestrator(db_path=db_path)
            llm_orch._run_worker(
                limit=20,
                backend="ollama",
                model_name="mock-qwen",
                resolved_url="http://127.0.0.1:11434",
                force=False,
                auto_cluster_topics=True,
                track_ids=None,
            )
            st_llm = llm_orch.get_status()
            assert st_llm["analyzed"] == 4
            assert st_llm["errors"] == 0
            # Track 1 y Track 5 tienen la misma letra normalizada -> solo 3 llamadas al LLM en lugar de 4,
            # todas reutilizando cliente httpx persistente (client is not None).
            assert len(llm_calls) == 3
            assert all(used_persistent_client for used_persistent_client, _ in llm_calls)
        finally:
            llm_svc._resolve_backend_and_model_with_url = orig_resolve
            llm_svc._call_ollama_chat = orig_ollama

        # 6. Validar asignación incremental en analyze_single_track y backfill automático 384D -> 768D
        topics_before = fetch_lyric_topics(db_path=db_path)
        assert len(topics_before) >= 1
        orig_res6 = llm_svc._resolve_backend_and_model_with_url
        orig_ol6 = llm_svc._call_ollama_chat
        try:
            llm_svc._resolve_backend_and_model_with_url = lambda *a, **kw: ("ollama", "mock-qwen", "http://127.0.0.1:1234/v1")
            llm_svc._call_ollama_chat = lambda *a, **kw: json.dumps({
                "macro_theme_id": 7,
                "sub_topics": ["Cosmos y Mar"],
                "summary": "Noche contemplando estrellas sobre el mar.",
                "emotional_tone": "Etéreo",
                "lyric_valence": 0.35,
                "poetic_density": 0.78,
                "key_quote": "Estrellas cielo mar noche",
            })
            llm_orch_single = LyricsLLMOrchestrator(db_path=db_path)
            single_res = llm_orch_single.analyze_single_track(
                track_id=4,
                backend="ollama",
                rebuild_clusters=False,
            )
            assert single_res is not None
        finally:
            llm_svc._resolve_backend_and_model_with_url = orig_res6
            llm_svc._call_ollama_chat = orig_ol6

        det4 = fetch_track_lyrics_detail(4, db_path=db_path)
        assert det4 is not None and len(det4["clustered_topics"]) >= 1

        # Verificar que un blob legacy de 384D se migra automáticamente a 768D E5 en _get_rag_bundle
        legacy_vec = np.ones(384, dtype=np.float32)
        with get_db_connection(db_path) as conn:
            conn.execute("UPDATE track_lyrics SET lyric_embedding_blob = ? WHERE track_id = 4;", (legacy_vec.tobytes(),))
            conn.commit()
        llm_svc._RAG_BUNDLE_CACHE.clear()

        # 7. Validar caché RAG en memoria (6 COMPLETED tracks) y búsqueda en LibraryAgentToolbox
        bundle1 = _get_rag_bundle(db_path=db_path)
        bundle2 = _get_rag_bundle(db_path=db_path)
        assert bundle1 is bundle2
        assert bundle1["emb_matrix"].shape == (6, 768)

        # Confirmar persistencia 768D tras backfill
        with get_db_connection(db_path) as conn:
            migrated_blob = conn.execute("SELECT lyric_embedding_blob FROM track_lyrics WHERE track_id = 4;").fetchone()[0]
        assert len(migrated_blob) == 768 * 4

        toolbox = LibraryAgentToolbox(bundle1, db_path=db_path)
        res_search = toolbox.tool_search_tracks_hybrid({"lyric_query": "estrellas cielo mar noche", "limit": 5})
        assert 4 in [t["track_id"] for t in res_search["tracks"]]

        # Verificar que un cambio en BD invalida automáticamente la caché RAG
        save_track_lyrics_llm_batch(
            [
                {
                    "track_id": 2,
                    "title": "Cadenas Rotas",
                    "artist": "Frente Urbano",
                    "plain_lyrics": "Pueblo en lucha contra el sistema y la injusticia\nRompemos las cadenas en la calle\n",
                    "llm_model": "batch-test",
                    "macro_theme_id": 3,
                    "sub_topics": ["Protesta Social"],
                    "summary": "Himno de protesta y resistencia.",
                    "emotional_tone": "Combativo",
                    "lyric_valence": -0.3,
                    "poetic_density": 0.65,
                    "key_quote": "Rompemos las cadenas en la calle",
                    "embedding": compute_lyric_embedding("protesta sistema cadenas calle"),
                }
            ],
            db_path=db_path,
        )
        bundle3 = _get_rag_bundle(db_path=db_path)
        assert bundle3 is not bundle1

        # 8. Validar que reset_llm=True en save_track_lyrics_atomic limpia análisis LLM y temas agrupados previos
        det4_before = fetch_track_lyrics_detail(4, db_path=db_path)
        assert det4_before is not None
        assert det4_before["llm_status"] == "analyzed"
        assert det4_before["summary"] != ""
        assert det4_before["macro_theme_id"] is not None
        assert len(det4_before["sub_topics"]) >= 1
        assert len(det4_before["clustered_topics"]) >= 1

        save_track_lyrics_atomic(
            track_id=4,
            lyrics_status="not_found",
            source="",
            reset_llm=True,
            db_path=db_path,
        )
        det4_after = fetch_track_lyrics_detail(4, db_path=db_path)
        assert det4_after is not None
        assert det4_after["lyrics_status"] == "not_found"
        assert det4_after["llm_status"] == "skipped"
        assert det4_after["summary"] == ""
        assert det4_after["macro_theme_id"] is None
        assert det4_after["sub_topics"] == []
        assert det4_after["clustered_topics"] == []


def test_ollama_vram_unload_on_finish() -> None:
    """Verifica que _unload_ollama_model envíe keep_alive=0 a Ollama y omita LM Studio."""
    calls: list[tuple[str, dict]] = []

    class _FakeResp:
        status_code = 200

    class _FakeClient:
        def post(self, url: str, json: dict, timeout: float = 5.0) -> _FakeResp:
            calls.append((url, json))
            return _FakeResp()

    fake_client = _FakeClient()
    assert llm_svc._unload_ollama_model("http://localhost:11434", "qwen2.5:7b-instruct", client=fake_client) is True
    assert calls == [("http://localhost:11434/api/generate", {"model": "qwen2.5:7b-instruct", "keep_alive": 0})]

    calls.clear()
    # LM Studio (:1234 o /v1) debe omitirse sin error
    assert llm_svc._unload_ollama_model("http://localhost:1234/v1", "local-model", client=fake_client) is False
    assert calls == []


def test_rag_artist_detection_and_profiling() -> None:
    """Verifica detección de artistas (incluyendo símbolos/leet), muestreo estratificado y estadísticas."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "test_rag_artist.db"
        _seed_sample_tracks(db_path)

        extra_tracks = [
            (10, "E:/Test/sb1.flac", "$uicideboy$", "Antarctica", "Dark Trap", '{"bpm": 136.0, "rms_energy_mean": 0.25, "tonal_mode": 0}', 7, ["Depresión", "Soledad"], "Letras oscuras sobre vacío y lucha interna.", "Agonía", -0.75, "Cold nights fading out"),
            (11, "E:/Test/sb2.flac", "$uicideboy$", "1000 Blunts", "Dark Trap", '{"bpm": 140.0, "rms_energy_mean": 0.27, "tonal_mode": 0}', 7, ["Adicciones", "Oscuridad"], "Referencias a excesos y aislamiento urbano.", "Sombrio", -0.60, "Smoke filling up my lungs"),
            (12, "E:/Test/sb3.flac", "$uicideboy$", "Avalon", "Dark Trap", '{"bpm": 122.0, "rms_energy_mean": 0.23, "tonal_mode": 0}', 6, ["Introspectiva", "Superación"], "Reflexión sobre el pasado y cicatrices.", "Introspectivo", -0.35, "Looking back at the shadows"),
            (13, "E:/Test/not1.flac", "$NOT", "GOSHA", "Hip Hop", '{"bpm": 144.0, "rms_energy_mean": 0.24, "tonal_mode": 0}', 4, ["Actitud Urbana"], "Narrativa callejera directa.", "Confiado", 0.05, "Moving fast through the night"),
            (14, "E:/Test/bones1.flac", "Bones", "HDMI", "Cloud Rap", '{"bpm": 130.0, "rms_energy_mean": 0.21, "tonal_mode": 0}', 7, ["Oscuridad Digital"], "Estética lo-fi y melancolía.", "Frío", -0.45, "Static on the screen"),
            (15, "E:/Test/alg1.flac", "Allegaeon", "Into Embers", "Tech Death", '{"bpm": 170.0, "rms_energy_mean": 0.29, "tonal_mode": 0}', 7, ["Renacimiento", "Caos Interno"], "Fuego interior y destrucción existencial.", "Intenso", -0.65, "Into embers we fall"),
            (16, "E:/Test/alg2.flac", "Allegaeon", "The Arbiters", "Tech Death", '{"bpm": 111.0, "rms_energy_mean": 0.28, "tonal_mode": 0}', 7, ["Juicio y Destrucción"], "Desperdicio biológico y juicio final.", "Oscuro", -0.80, "This world encased in biological waste"),
        ]
        with get_db_connection(db_path) as conn:
            for tid, fpath, artist, title, genre, sm_json, *_rest in extra_tracks:
                album_name = "DAMNUM" if tid == 15 else ("Apoptosis" if tid == 16 else "Album")
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 'f.flac', 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, ?, 2022,
                        0, 'C minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        ?, '{}', '{}',
                        '2026-11-14T12:00:00Z', '2026-11-14T12:00:00Z'
                    );
                    """,
                    (tid, fpath, f"h_{tid}", title, artist, album_name, genre, sm_json),
                )
            conn.commit()

        for tid, _fpath, artist, title, _genre, _sm, mid, subs, summ, tone, val, quote in extra_tracks:
            plain = f"{summ}\n{quote}\n"
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="lrclib",
                language="en",
                is_synced=0,
                plain_lyrics=plain,
                db_path=db_path,
            )
            emb = compute_lyric_embedding(f"{summ} {' '.join(subs)} {plain}")
            save_track_lyrics_llm_atomic(
                track_id=tid,
                llm_model="test-heuristic",
                macro_theme_id=mid,
                sub_topics=subs,
                summary=summ,
                emotional_tone=tone,
                lyric_valence=val,
                poetic_density=0.55,
                key_quote=quote,
                embedding=emb,
                db_path=db_path,
            )

        # También analizar track 2 (Frente Urbano) y track 1 (Aurora Synth)
        save_track_lyrics_atomic(track_id=1, lyrics_status="found", source="local_txt", language="en", is_synced=0, plain_lyrics="Broken heart tears alone", db_path=db_path)
        save_track_lyrics_llm_atomic(track_id=1, llm_model="test", macro_theme_id=2, sub_topics=["Desamor"], summary="Pérdida afectiva.", emotional_tone="Triste", lyric_valence=-0.5, poetic_density=0.5, key_quote="Broken heart tears alone", embedding=compute_lyric_embedding("desamor broken heart tears"), db_path=db_path)
        save_track_lyrics_atomic(track_id=2, lyrics_status="found", source="local_txt", language="es", is_synced=0, plain_lyrics="Protesta y rebeldía contra el sistema", db_path=db_path)
        save_track_lyrics_llm_atomic(track_id=2, llm_model="test", macro_theme_id=3, sub_topics=["Protesta Social"], summary="Himno de protesta.", emotional_tone="Combativo", lyric_valence=-0.2, poetic_density=0.6, key_quote="Protesta y rebeldía contra el sistema", embedding=compute_lyric_embedding("protesta rebeldia sistema"), db_path=db_path)

        bundle_art = _get_rag_bundle(db_path=db_path)
        toolbox = LibraryAgentToolbox(bundle_art, db_path=db_path)

        # 1. Resolución con símbolos ($uicideboy$, $NOT) y variante leet (suicideboys)
        res_ent = toolbox.tool_resolve_library_entities({
            "artists": ["suicideboys", "Frente Urbano", "$NOT", "Bones"],
            "albums": ["Damnum"],
        })
        resolved_names = {a["canonical"] for a in res_ent["artists"]}
        assert "$uicideboy$" in resolved_names
        assert "Frente Urbano" in resolved_names
        assert "$NOT" in resolved_names
        assert "Bones" in resolved_names
        assert any(al["canonical"] == "DAMNUM" for al in res_ent["albums"])

        # 2. Perfil de artista con símbolos ($uicideboy$)
        prof_sb = toolbox.tool_get_entity_profile_and_stats({"entity_type": "artist", "entity_name": "$uicideboy$"})
        assert prof_sb["found"] is True
        assert prof_sb["track_count"] == 3
        assert {t["track_id"] for t in prof_sb["representative_tracks"]} == {10, 11, 12}

        # 3. Búsqueda híbrida filtrada por artista + tema lírico (suicideboys sobre adicciones)
        res_sb_addict = toolbox.tool_search_tracks_hybrid({
            "artists": ["suicideboys"],
            "lyric_query": "adicciones drogas dependencia",
            "limit": 5,
        })
        assert res_sb_addict["tracks"]
        assert all(t["artist"] == "$uicideboy$" for t in res_sb_addict["tracks"])
        assert res_sb_addict["tracks"][0]["track_id"] == 11

        # 4. Perfil de artista estándar (Frente Urbano) y desambiguación ($NOT, Bones, DAMNUM)
        prof_fu = toolbox.tool_get_entity_profile_and_stats({"entity_type": "artist", "entity_name": "Frente Urbano"})
        assert [t["track_id"] for t in prof_fu["representative_tracks"]] == [2]

        prof_not = toolbox.tool_get_entity_profile_and_stats({"entity_type": "artist", "entity_name": "$NOT"})
        assert [t["track_id"] for t in prof_not["representative_tracks"]] == [13]

        prof_bones = toolbox.tool_get_entity_profile_and_stats({"entity_type": "artist", "entity_name": "Bones"})
        assert [t["track_id"] for t in prof_bones["representative_tracks"]] == [14]

        # 5. Filtrado combinado por álbum y artista + lectura de letra íntegra
        res_album = toolbox.tool_search_tracks_hybrid({"artists": ["Allegaeon"], "albums": ["Damnum"], "limit": 5})
        assert [t["track_id"] for t in res_album["tracks"]] == [15]
        full_lyrics_res = toolbox.tool_get_full_track_lyrics({"track_ids": [15]})
        assert len(full_lyrics_res["tracks"]) == 1
        assert full_lyrics_res["tracks"][0]["track_id"] == 15
        assert "into embers we fall" in full_lyrics_res["tracks"][0]["plain_lyrics"].lower()


def test_qwen_context_and_metrics_toggle() -> None:
    """Valida contexto largo sin métricas extra en extracción y toggle de métricas acústicas en RAG."""
    # 1. Extracción: soporta letras > 3600 chars sin inyectar métricas DSP
    long_verse = "Shadows dancing in the silent obsidian night forevermore\n"
    long_lyrics = (long_verse * 120).strip()  # > 6000 chars
    assert len(long_lyrics) > 5000
    ext_msgs = _build_extraction_messages("Obsidian", "Nocturnal", "Metal", long_lyrics)
    user_ext = ext_msgs[1]["content"]
    assert user_ext.count("Shadows dancing in the silent obsidian night forevermore") == 120
    for forbidden in ("BPM", "Camelot", "RMS", "Brillo", "tonal_mode"):
        assert forbidden not in user_ext

    # 2. RAG Chatbot: toggle include_acoustic_metrics False vs True
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "test_toggle_rag.db"
        _seed_sample_tracks(db_path)

        with get_db_connection(db_path) as conn:
            conn.execute(
                "UPDATE tracks SET camelot_code = '5A' WHERE id = 1;"
            )
            conn.commit()

        lyric1 = "Alone tonight crying over broken dreams and heartbreak\nTears fall in empty silence missing your goodbye"
        save_track_lyrics_atomic(
            track_id=1,
            lyrics_status="found",
            source="lrclib",
            language="en",
            is_synced=0,
            plain_lyrics=lyric1,
            db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=1,
            llm_model="Qwen/Qwen3.5-9B",
            macro_theme_id=2,
            sub_topics=["Desamor Nocturno"],
            summary="Canción melancólica sobre una ruptura.",
            emotional_tone="Melancólico",
            lyric_valence=-0.65,
            poetic_density=0.71,
            key_quote="Tears fall in empty silence",
            embedding=compute_lyric_embedding("desamor broken dreams heartbreak"),
            db_path=db_path,
        )

        captured_tool_calls: list[tuple[str, str, list]] = []
        orig_resolve = llm_svc._resolve_backend_and_model_with_url
        orig_agent_call = agent_svc._call_llm_with_tools_sync
        try:
            llm_svc._resolve_backend_and_model_with_url = lambda *a, **kw: ("ollama", "qwen/qwen3.5-9b", "http://127.0.0.1:1234/v1")

            def _capture_agent(messages, base_url, model_name, tools, max_tokens, num_ctx, client):
                captured_tool_calls.append((messages[0]["content"], json.dumps(messages, ensure_ascii=False), list(tools or [])))
                if len(messages) <= 2:
                    return (
                        "",
                        [{"id": "tc_q1", "type": "function", "function": {"name": "get_full_track_lyrics", "arguments": json.dumps({"track_ids": [1]})}}],
                        "tool_calls",
                    )
                return ("### Respuesta simulada\n- **Midnight Tears** (Aurora Synth, 128 BPM, 5A Menor): 'Tears fall in empty silence'.", [], "stop")

            agent_svc._call_llm_with_tools_sync = _capture_agent

            res_chat = query_lyrics_chatbot(
                query="de que habla Aurora Synth?",
                backend="ollama",
                db_path=db_path,
            )
            assert res_chat["used_backend"] == "ollama"
            assert 1 in res_chat["matched_track_ids"]
            sys_prompt, full_msgs_json, passed_tools = captured_tool_calls[-1]
            assert len(captured_tool_calls[0][2]) == 6  # Las 6 herramientas registradas
            assert "Alone tonight crying over broken dreams" in full_msgs_json
            assert "128" in full_msgs_json
            assert "5A (Menor)" in full_msgs_json
            assert "Camelot" in sys_prompt
        finally:
            llm_svc._resolve_backend_and_model_with_url = orig_resolve
            agent_svc._call_llm_with_tools_sync = orig_agent_call


def test_multihop_rag_chatbot_flows() -> None:
    """Valida todos los flujos Multi-Hop RAG: álbum->otros álbumes, otras bandas, canción, comparativa, historial y cláusulas."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "test_multihop_rag.db"
        _seed_sample_tracks(db_path)

        # Poblar biblioteca variada con Allegaeon (4 álbumes, 1 lento en Damnum), $uicideboy$, Bones y Frente Urbano
        custom_tracks = [
            # Allegaeon — DAMNUM (macro 9 = Oscuridad y Conflicto)
            (20, "E:/Test/alg_d1.flac", "Allegaeon", "Into Embers", "DAMNUM", "Tech Death", 2022,
             '{"bpm": 170.0, "rms_energy_mean": 0.29, "tonal_mode": 0}',
             9, ["Angustia Existencial", "Caos Interno"], "Desintegración interior y vacío existencial ante las cenizas.",
             "['Oscuro', 'Desolador']", -0.92, "Into embers we collapse and fade"),
            (21, "E:/Test/alg_d2.flac", "Allegaeon", "Vermin", "DAMNUM", "Tech Death", 2022,
             '{"bpm": 90.0, "rms_energy_mean": 0.22, "tonal_mode": 0}',
             9, ["Angustia Existencial", "Vacío Existencial"], "Crítica a la autodestrucción humana y decadencia moral.",
             "Oscuro", -0.88, "Crawling through the ashes of our decay"),
            # Allegaeon — The Ossuary Lens (misma línea temática que DAMNUM)
            (22, "E:/Test/alg_o1.flac", "Allegaeon", "Driftwood", "The Ossuary Lens", "Tech Death", 2025,
             '{"bpm": 166.0, "rms_energy_mean": 0.28, "tonal_mode": 0}',
             9, ["Angustia Existencial", "Caos Interno"], "Abismo existencial, fragmentación mental y vacío.",
             "Desolador", -0.90, "Shattered bones adrift inside the void"),
            # Allegaeon — Apoptosis (afinidad media/alta con matices biológicos)
            (23, "E:/Test/alg_a1.flac", "Allegaeon", "The Arbiters", "Apoptosis", "Tech Death", 2019,
             '{"bpm": 158.0, "rms_energy_mean": 0.27, "tonal_mode": 0}',
             9, ["Muerte Celular", "Caos Interno"], "Muerte programada biológica y juicio final.",
             "Tenso", -0.78, "This world encased in biological waste"),
            # Allegaeon — Roundabout (divergente: macro 5 Introspección, valencia positiva)
            (24, "E:/Test/alg_r1.flac", "Allegaeon", "Roundabout", "Roundabout", "Prog Metal", 2020,
             '{"bpm": 134.0, "rms_energy_mean": 0.21, "tonal_mode": 1}',
             5, ["Reflexión Temporal", "Viaje Espiritual"], "Reflexión serena sobre el tiempo y la memoria.",
             "Contemplativo", 0.25, "Mountains come out of the sky and stand there"),
            # Otras bandas en biblioteca: $uicideboy$ (oscuridad similar) y Bones
            (25, "E:/Test/sb_1.flac", "$uicideboy$", "Antarctica", "Dark Glacier", "Dark Trap", 2016,
             '{"bpm": 136.0, "rms_energy_mean": 0.25, "tonal_mode": 0}',
             9, ["Angustia Existencial", "Soledad"], "Vacío existencial, oscuridad y aislamiento frío.",
             "Agonía", -0.85, "Locked inside my mind fading into the dark"),
            (26, "E:/Test/bn_1.flac", "Bones", "RestInPeace", "PaidProgramming2", "Cloud Rap", 2016,
             '{"bpm": 124.0, "rms_energy_mean": 0.20, "tonal_mode": 0}',
             9, ["Oscuridad Urbana", "Caos Interno"], "Sombras nocturnas y desencanto existencial.",
             "Frío", -0.60, "Shadows creeping silent in the midnight fog"),
        ]
        with get_db_connection(db_path) as conn:
            for tid, fpath, artist, title, album, genre, year, sm_json, *_rest in custom_tracks:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 'f.flac', 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, ?, ?,
                        0, 'C minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        ?, '{}', '{}',
                        '2026-11-14T12:00:00Z', '2026-11-14T12:00:00Z'
                    );
                    """,
                    (tid, fpath, f"h_{tid}", title, artist, album, genre, year, sm_json),
                )
            conn.commit()

        for tid, _fp, artist, title, album, _g, _y, _sm, mid, subs, summ, tone, val, quote in custom_tracks:
            plain = f"{summ}\n{quote}\n"
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="lrclib",
                language="en",
                is_synced=0,
                plain_lyrics=plain,
                db_path=db_path,
            )
            emb = compute_lyric_embedding(
                f"{llm_svc.MACRO_THEME_BY_ID[mid]['name']} {' '.join(subs)} {summ} {plain}"
            )
            save_track_lyrics_llm_atomic(
                track_id=tid,
                llm_model="Qwen/Qwen3.5-9B",
                macro_theme_id=mid,
                sub_topics=subs,
                summary=summ,
                emotional_tone=tone,
                lyric_valence=val,
                poetic_density=0.75,
                key_quote=quote,
                embedding=emb,
                db_path=db_path,
            )

        bundle_mh = _get_rag_bundle(db_path=db_path)
        tb = LibraryAgentToolbox(bundle_mh, db_path=db_path)

        # Caso 1: Perfil de álbum Damnum + perfil completo de discografía Allegaeon
        alb_dam = tb.tool_search_tracks_hybrid({"artists": ["Allegaeon"], "albums": ["Damnum"], "limit": 10})
        assert {t["track_id"] for t in alb_dam["tracks"]} == {20, 21}

        prof_all = tb.tool_get_entity_profile_and_stats({"entity_type": "artist", "entity_name": "Allegaeon"})
        assert prof_all["found"] is True
        assert {"DAMNUM", "Apoptosis", "Roundabout"}.issubset({a["name"] for a in prof_all["top_albums"]})

        # Caso 2: Descubrimiento de otros artistas similares excluyendo al artista semilla (find_similar_or_contrasting_music)
        sim_other = tb.tool_find_similar_or_contrasting_music({
            "seed_track_ids": [20],
            "similarity_dimension": "lyrics",
            "exclude_seed_artists": True,
            "limit": 10,
        })
        sim_ids = [t["track_id"] for t in sim_other["tracks"]]
        assert all(tid not in sim_ids for tid in (20, 21, 22, 23, 24))
        assert any(tid in sim_ids for tid in (25, 26))

        # Caso 3: Exclusión negativa explícita en search_tracks_hybrid (que no sean de Allegaeon)
        excl_res = tb.tool_search_tracks_hybrid({
            "lyric_query": "angustia existencial vacio oscuridad",
            "exclude_artists": ["Allegaeon"],
            "limit": 10,
        })
        excl_ids = [t["track_id"] for t in excl_res["tracks"]]
        assert all(tid not in excl_ids for tid in (20, 21, 22, 23, 24))
        assert any(tid in excl_ids for tid in (25, 26))

        # Caso 4: Comparación lado a lado entre álbumes y entre artistas (compare_library_entities)
        cmp_alb = tb.tool_compare_library_entities({"entity_type": "album", "entity_names": ["DAMNUM", "Roundabout"]})
        assert len(cmp_alb["profiles"]) == 2
        assert {p["name"] for p in cmp_alb["profiles"]} == {"DAMNUM", "Roundabout"}
        assert len(cmp_alb["pairwise_similarities"]) == 1

        cmp_art = tb.tool_compare_library_entities({"entity_type": "artist", "entity_names": ["$uicideboy$", "Bones"]})
        assert len(cmp_art["profiles"]) == 2
        assert len(cmp_art["pairwise_similarities"]) == 1

        # Caso 5: Filtro rápido (>150 BPM) excluyendo Roundabout (134 BPM) y pista lenta 21 (90 BPM)
        fast_all = tb.tool_search_tracks_hybrid({"artists": ["Allegaeon"], "bpm_range": [150, 300], "limit": 10})
        fast_ids = {t["track_id"] for t in fast_all["tracks"]}
        assert {20, 22, 23}.issubset(fast_ids)
        assert 21 not in fast_ids and 24 not in fast_ids

        # Caso 6: Bucle multi-salto agéntico end-to-end (2 llamadas a herramientas + síntesis final)
        captured_turns: list[int] = []
        orig_resolve = llm_svc._resolve_backend_and_model_with_url
        orig_agent = agent_svc._call_llm_with_tools_sync
        try:
            llm_svc._resolve_backend_and_model_with_url = lambda *a, **kw: ("ollama", "qwen/qwen3.5-9b", "http://127.0.0.1:1234/v1")

            def _mock_agent_multihop(messages, base_url, model_name, tools, max_tokens, num_ctx, client):
                captured_turns.append(len(messages))
                if len(messages) == 2:
                    return (
                        "",
                        [{"id": "tc_1", "type": "function", "function": {"name": "search_tracks_hybrid", "arguments": json.dumps({"artists": ["Allegaeon"], "albums": ["Damnum"]})}}],
                        "tool_calls",
                    )
                if len(messages) == 4:
                    return (
                        "",
                        [{"id": "tc_2", "type": "function", "function": {"name": "find_similar_or_contrasting_music", "arguments": json.dumps({"seed_track_ids": [20], "exclude_seed_artists": True})}}],
                        "tool_calls",
                    )
                return ("### Análisis Multi-Hop Agéntico\n- Allegaeon conecta con $uicideboy$ en vacío existencial.", [], "stop")

            agent_svc._call_llm_with_tools_sync = _mock_agent_multihop
            res_mh = query_lyrics_chatbot(
                query='Explora "Damnum" de Allegaeon y dime qué otros artistas comparten esa oscuridad',
                backend="ollama",
                db_path=db_path,
            )
            assert res_mh["used_backend"] == "ollama"
            assert len(captured_turns) == 3
            assert any("search_tracks_hybrid" in st for st in res_mh["retrieval_steps"])
            assert any("find_similar_or_contrasting_music" in st for st in res_mh["retrieval_steps"])
            assert any(tid in res_mh["matched_track_ids"] for tid in (25, 26))
        finally:
            llm_svc._resolve_backend_and_model_with_url = orig_resolve
            agent_svc._call_llm_with_tools_sync = orig_agent


def test_dynamic_chat_suggestions_variety() -> None:
    # 1. Generación dinámica con todas las señales (años, duración, brillo, camelot, escucha, embeddings 768D)
    rng = np.random.default_rng(42)
    base_vec = rng.normal(size=(768,)).astype(np.float32)
    base_vec /= np.linalg.norm(base_vec)

    corpus = []
    emb_rows = []
    specs = [
        ("Aurora Boreal", "Vientos del Sur", 1998, "Indie Rock", "es", 1, "8A", 340.0, 1300.0, 128.0, 0.22, -0.45, 0.78, 1, 25, "Nostálgico", ["memoria", "viaje"]),
        ("Aurora Boreal", "Vientos del Sur", 1998, "Indie Rock", "es", 0, "8A", 130.0, 2900.0, 90.0, 0.10, 0.42, 0.72, 1, 18, "Luminoso", ["esperanza", "viaje"]),
        ("Aurora Boreal", "Vientos del Sur", 1998, "Indie Rock", "es", 0, "8A", 210.0, 2100.0, 110.0, 0.15, -0.35, 0.68, 0, 0, "Melancólico", ["memoria"]),
        ("Aurora Boreal", "Horizonte Nuevo", 2016, "Indie Rock", "es", 1, "9B", 360.0, 1400.0, 145.0, 0.25, 0.55, 0.80, 1, 0, "Esperanzador", ["futuro", "viaje"]),
        ("Aurora Boreal", "Horizonte Nuevo", 2016, "Indie Rock", "es", 1, "9B", 200.0, 2750.0, 88.0, 0.08, 0.48, 0.74, 0, 12, "Sereno", ["futuro"]),
        ("Aurora Boreal", "Horizonte Nuevo", 2016, "Indie Rock", "es", 0, "9B", 115.0, 1500.0, 74.0, 0.09, -0.50, 0.71, 0, 0, "Melancólico", ["soledad"]),
        ("Neon Ghosts", "City Pulse", 1998, "Synthpop", "en", 0, "8A", 310.0, 1450.0, 132.0, 0.24, 0.35, 0.75, 1, 40, "Euforia", ["noche", "viaje"]),
        ("Neon Ghosts", "City Pulse", 1998, "Synthpop", "en", 1, "5A", 140.0, 2800.0, 92.0, 0.11, -0.38, 0.66, 0, 0, "Irónico", ["noche"]),
        ("Neon Ghosts", "City Pulse", 1998, "Synthpop", "en", 0, "5A", 240.0, 2850.0, 125.0, 0.21, -0.42, 0.73, 0, 5, "Sombrío", ["soledad", "noche"]),
        ("Neon Ghosts", "City Pulse", 1998, "Synthpop", "en", 1, "5A", 195.0, 1400.0, 84.0, 0.09, 0.38, 0.69, 1, 30, "Nostálgico", ["memoria"]),
        ("Solar Flare", "Desert Echoes", 2022, "Post-Rock", "en", 1, "8A", 410.0, 1500.0, 76.0, 0.09, 0.44, 0.82, 0, 0, "Contemplativo", ["naturaleza", "viaje"]),
        ("Solar Flare", "Desert Echoes", 2022, "Post-Rock", "en", 0, "8A", 350.0, 2700.0, 142.0, 0.23, -0.40, 0.79, 0, 14, "Melancólico", ["naturaleza", "soledad"]),
        ("Solar Flare", "Desert Echoes", 2022, "Post-Rock", "en", 0, "8A", 120.0, 2650.0, 95.0, 0.11, -0.32, 0.67, 1, 22, "Nostálgico", ["memoria"]),
        ("Solar Flare", "Desert Echoes", 2022, "Post-Rock", "en", 1, "8A", 220.0, 1450.0, 122.0, 0.20, 0.31, 0.71, 0, 0, "Esperanzador", ["futuro"]),
    ]
    for idx, (art, alb, yr, gen, lang, mode, cam, dur, cent, bpm, rms, val, poet, rating_flag, plays, tone, subs) in enumerate(specs, start=1):
        macro_id = ((idx - 1) % 5) + 1
        vec = base_vec.copy() if idx in (1, 11) else rng.normal(size=(768,)).astype(np.float32)
        vec /= np.linalg.norm(vec)
        emb_rows.append(vec)
        corpus.append({
            "id": idx,
            "title": f"Track {idx} Horizon",
            "artist": art,
            "album": alb,
            "year": yr,
            "genre": gen,
            "language": lang,
            "tonal_mode": mode,
            "camelot_code": cam,
            "duration_sec": dur,
            "spectral_centroid_mean": cent,
            "bpm": bpm,
            "rms_energy_mean": rms,
            "lyric_valence": val,
            "poetic_density": poet,
            "user_rating": 5.0 if rating_flag else 0.0,
            "user_play_count": plays,
            "emotional_tone": tone,
            "sub_topics": subs,
            "macro_theme_id": macro_id,
            "macro_theme_name": llm_svc.MACRO_THEME_BY_ID[macro_id]["name"],
            "key_quote": f"Bajo el cielo infinito camina la sombra número {idx}",
            "embedding": vec,
        })

    fake_bundle = {
        "corpus": corpus,
        "emb_matrix": np.vstack(emb_rows),
    }
    orig_get_bundle = llm_svc._get_rag_bundle
    try:
        llm_svc._get_rag_bundle = lambda db_path=None: fake_bundle
        with llm_svc._SUGGESTION_HISTORY_LOCK:
            llm_svc._RECENT_SUGGESTION_KEYS.clear()
            llm_svc._RECENT_SUGGESTION_FAMILIES.clear()

        seen_all: set[str] = set()
        for _ in range(10):
            res = llm_svc.generate_initial_chat_suggestions(count=6)
            qs = res["questions"]
            assert len(qs) == 6
            assert len({llm_svc._suggestion_key(q) for q in qs}) == 6
            seen_all.update(qs)
        # En 10 tandas consecutivas de 6 debe generar alta variedad (>18 únicas) e incluir sugerencias con scrobbles de Last.fm
        assert len(seen_all) >= 18
        joined_suggs = " || ".join(seen_all)
        assert "Last.fm" in joined_suggs
        assert ("scrobbles" in joined_suggs or "escuchas" in joined_suggs)

        # Validación directa de familias: desambiguación de sub-temas y contexto de artista en I30f
        fams_built = llm_svc._build_initial_suggestion_families(
            bundle=fake_bundle,
            corpus=corpus,
            emb_matrix=fake_bundle["emb_matrix"],
            active_items=corpus,
        )
        fam_map = {fid: cands for _grp, fid, _kind, cands in fams_built}
        assert "playlist_from_scrobble_dna" in fam_map
        scrobble_dna_cands = fam_map["playlist_from_scrobble_dna"]
        sub_dna_cands = [
            (q, tags) for q, tags in scrobble_dna_cands
            if "propón 5 pistas sin reproducir" in q
        ]
        assert sub_dna_cands, scrobble_dna_cands
        for q_dna, tags_dna in sub_dna_cands:
            assert q_dna.startswith('El tema "'), q_dna
            assert "destaca entre tus canciones" not in q_dna
            assert any(f"({art})" in q_dna for art in ("Aurora Boreal", "Neon Ghosts", "Solar Flare")), q_dna
            assert len(tags_dna) >= 1
        for fid_sub in ("album_subtopic", "artist_subtopic", "sub_across_artists", "sub_valence_extremes"):
            if fid_sub in fam_map:
                assert all("tema" in q.lower() for q, _tags in fam_map[fid_sub]), fam_map[fid_sub]

        # Inyección de playcounts en estadísticas del agente y serialización DTO
        tb_sugg = LibraryAgentToolbox({
            "corpus": corpus,
            "emb_matrix": fake_bundle["emb_matrix"],
            "artist_catalog": llm_svc._build_field_catalog(
                corpus,
                field="artist",
                norm_field="_artist_norm",
                merge_leading_article=True,
            ),
        })
        prof_ab = tb_sugg.tool_get_entity_profile_and_stats(
            {"entity_type": "artist", "entity_name": "Aurora Boreal"}
        )
        assert prof_ab["found"] is True
        assert prof_ab["total_scrobbles"] == 55
        assert prof_ab["representative_tracks"][0]["user_play_count"] == 25
        serialized = llm_svc._serialize_matched_track(1.0, corpus[0])
        assert serialized["user_play_count"] == 25

        # Corpus insuficiente (<4) devuelve defaults sin fallar
        llm_svc._get_rag_bundle = lambda db_path=None: {"corpus": corpus[:2], "emb_matrix": np.zeros((0, 768), dtype=np.float32)}
        res_small = llm_svc.generate_initial_chat_suggestions(count=4)
        assert len(res_small["questions"]) == 4
    finally:
        llm_svc._get_rag_bundle = orig_get_bundle

    # 3. Flujo RAG end-to-end con playcounts en SQLite + invalidación por firma de Last.fm
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_playcount_rag.db"
        _seed_sample_tracks(db_path)
        with get_db_connection(db_path) as conn:
            conn.execute("UPDATE tracks SET user_play_count = 35 WHERE id = 1;")
            conn.execute("UPDATE tracks SET user_play_count = 0 WHERE id = 2;")
            conn.commit()
        save_track_lyrics_atomic(
            track_id=1, lyrics_status="found", source="lrclib", language="en", is_synced=0,
            plain_lyrics="Alone tonight crying over broken dreams", db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=1, llm_model="test", macro_theme_id=2, sub_topics=["Desamor"],
            summary="Ruptura nocturna.", emotional_tone="Melancólico", lyric_valence=-0.6,
            poetic_density=0.72, key_quote="Alone tonight crying",
            embedding=compute_lyric_embedding("desamor noche ruptura"), db_path=db_path,
        )
        save_track_lyrics_atomic(
            track_id=2, lyrics_status="found", source="local_txt", language="es", is_synced=0,
            plain_lyrics="Pueblo en lucha contra el sistema y la injusticia", db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=2, llm_model="test", macro_theme_id=3, sub_topics=["Protesta"],
            summary="Lucha social.", emotional_tone="Combativo", lyric_valence=-0.3,
            poetic_density=0.68, key_quote="Pueblo en lucha",
            embedding=compute_lyric_embedding("protesta sistema lucha"), db_path=db_path,
        )

        b1 = _get_rag_bundle(db_path=db_path)
        tb_plays = LibraryAgentToolbox(b1, db_path=db_path)
        res_top = tb_plays.tool_search_tracks_hybrid({"min_play_count": 1, "sort_by": "most_played", "limit": 5})
        assert [t["track_id"] for t in res_top["tracks"]] == [1]
        assert res_top["tracks"][0]["user_play_count"] == 35

        res_zero = tb_plays.tool_search_tracks_hybrid({"only_unplayed": True, "sort_by": "most_poetic", "limit": 5})
        assert res_zero["tracks"][0]["track_id"] == 2
        assert res_zero["tracks"][0]["user_play_count"] == 0

        # Invalidación de caché RAG cuando cambia user_play_count en SQLite
        from database import invalidate_lastfm_overlay_cache
        with get_db_connection(db_path) as conn:
            conn.execute("UPDATE tracks SET user_play_count = 42 WHERE id = 1;")
            conn.commit()
        invalidate_lastfm_overlay_cache()
        b2 = _get_rag_bundle(db_path=db_path)
        assert b2 is not b1


def test_album_holistic_analysis_option2() -> None:
    """Prueba integral de Opción 2: análisis holístico por álbum, enlaces a pistas, RAG y rutas FastAPI."""
    import time
    from database import (
        fetch_albums_for_lyrics_llm,
        fetch_lyric_albums,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_albums.db"
        init_db(db_path)

        with get_db_connection(db_path) as conn:
            sample_tracks = [
                (101, "01 - Opening Shadow.flac", "Eclipse", "Nocturne Band", "Concept LP", "Prog Metal", 2024, '{"bpm": 110.0, "tonal_mode": 0}'),
                (102, "02 - Fractured Mirror.flac", "Fractured Mirror", "Nocturne Band", "Concept LP", "Prog Metal", 2024, '{"bpm": 135.0, "tonal_mode": 0}'),
                (103, "03 - Dawn Horizon.flac", "Dawn Horizon", "Nocturne Band", "Concept LP", "Prog Metal", 2024, '{"bpm": 96.0, "tonal_mode": 1}'),
                (104, "01 - Random Hit.flac", "Random Hit", "Various Artists", "Summer Hits", "Pop", 2024, '{"bpm": 120.0, "tonal_mode": 1}'),
                (105, "02 - Random Two.flac", "Random Two", "Various Artists", "Summer Hits", "Pop", 2024, '{"bpm": 122.0, "tonal_mode": 1}'),
                (106, "04 - Fractured Mirror (Score).flac", "Fractured Mirror (Score)", "Nocturne Band", "Concept LP", "Prog Metal", 2024, '{"bpm": 135.0, "tonal_mode": 0}'),
            ]
            for tid, fname, title, artist, album, genre, yr, sm_json in sample_tracks:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, ?, 'E:/Test', 2048, ?,
                        'FLAC', ?, ?, ?, ?, ?,
                        0, 'A minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        ?, '{}', '{}',
                        '2026-11-17T12:00:00Z', '2026-11-17T12:00:00Z'
                    );
                    """,
                    (tid, f"E:/Test/{fname}", fname, f"h_{tid}", title, artist, album, genre, yr, sm_json),
                )
            conn.execute("UPDATE tracks SET user_play_count = 18 WHERE id = 101;")
            conn.execute("UPDATE tracks SET user_play_count = 12 WHERE id = 102;")
            conn.execute("UPDATE tracks SET user_play_count = 0 WHERE id = 103;")
            conn.commit()

        lyrics_map = {
            101: "Darkness descends over the silent city, shadows whisper fear inside my mind",
            102: "Looking at the broken mirror, searching truth inside my soul and memories",
            103: "Light breaks over the horizon, wings of freedom rising above the ocean",
            104: "Dance all night at the club party tonight",
            105: "Summer sunshine party drink celebrate",
            106: "Looking at the broken mirror, searching truth inside my soul and memories",
        }
        for tid, lyr in lyrics_map.items():
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="local_txt",
                language="en",
                is_synced=0,
                plain_lyrics=lyr,
                db_path=db_path,
            )

        # 1. Elegibilidad: Various Artists debe excluirse y Concept LP de Nocturne Band debe agruparse (3 pistas sin duplicado Score)
        cands = fetch_albums_for_lyrics_llm(limit=50, force=False, db_path=db_path)
        assert len(cands) == 1
        assert cands[0]["album_name"] == "Concept LP"
        assert [t["id"] for t in cands[0]["tracks"]] == [101, 102, 103]

        # 2. Ejecutar AlbumLyricsLLMOrchestrator con LLM mockeado
        orig_resolve = llm_svc._resolve_backend_and_model_with_url
        orig_ollama = llm_svc._call_ollama_chat
        orig_unload = llm_svc._unload_ollama_model
        captured_prompts = []
        try:
            llm_svc._resolve_backend_and_model_with_url = lambda b="auto", m=None: ("ollama", "qwen-65k-test", "http://127.0.0.1:11434")
            llm_svc._unload_ollama_model = lambda *a, **kw: True

            def _mock_album_llm(messages, base_url, model_name, expect_json=True, max_tokens=1500, client=None, meta=None):
                captured_prompts.append(messages[-1]["content"])
                return json.dumps(
                    {
                        "macro_theme_id": 9,
                        "secondary_macro_theme_id": 12,
                        "narrative_type": "story_concept",
                        "sub_topics": ["Crisis Existencial", "Redención y Libertad"],
                        "concept_summary": "Trilogía sobre el descenso a la sombra interior, la crisis de identidad y la liberación final.",
                        "narrative_arc": "Comienza en angustia nocturna, atraviesa el espejo roto y culmina en amanecer liberador.",
                        "full_story": "En el primer acto el protagonista desciende a una ciudad silenciosa dominada por sombras.\n\nEn el segundo acto se enfrenta al espejo roto de sus memorias y culmina en un amanecer liberador sobre el océano.",
                        "story_acts": [
                            {
                                "act_title": "Acto I: Descenso Nocturno",
                                "track_range": "Pistas 1–2",
                                "summary": "El protagonista cae en el miedo interior y confronta sus recuerdos fracturados.",
                            },
                            {
                                "act_title": "Acto II: Amanecer",
                                "track_range": "Pista 3",
                                "summary": "Alcanza la catarsis y despliega alas de libertad sobre el horizonte.",
                            },
                        ],
                        "emotional_progression": "De la opresión oscura hacia la esperanza luminosa",
                        "recurring_motifs": ["sombras", "espejo", "horizonte"],
                        "dominant_tone": "Introspectivo / Ascendente",
                        "album_valence": -0.15,
                        "cohesion_score": 0.91,
                        "track_roles": [
                            {"track_id": 101, "role_in_album": "Prólogo nocturno que presenta el conflicto interno. " + ("Desarrolla el descenso por la ciudad silenciosa y el terror inicial. " * 5)},
                            {"track_id": 102, "role_in_album": "Nudo introspectivo frente al espejo roto donde el protagonista confronta su identidad fragmentada."},
                            {"track_id": 103, "role_in_album": "Desenlace catártico hacia la libertad cuando la luz rompe sobre el horizonte."},
                        ],
                    },
                    ensure_ascii=False,
                )

            llm_svc._call_ollama_chat = _mock_album_llm
            orch = llm_svc.AlbumLyricsLLMOrchestrator(db_path=db_path)
            orch.start(limit=20, backend="ollama")
            for _ in range(80):
                st = orch.get_status()
                if not st["is_running"]:
                    break
                time.sleep(0.05)

            st_final = orch.get_status()
            assert st_final["phase"] == "completed"
            assert st_final["analyzed"] == 1
            assert len(captured_prompts) == 1
            assert "PISTA 1/3" in captured_prompts[0] and "PISTA 3/3" in captured_prompts[0]
        finally:
            llm_svc._resolve_backend_and_model_with_url = orig_resolve
            llm_svc._call_ollama_chat = orig_ollama
            llm_svc._unload_ollama_model = orig_unload

        # 3. No debe volver a proponerse como pendiente si las pistas no cambiaron
        assert fetch_albums_for_lyrics_llm(limit=50, force=False, db_path=db_path) == []

        # 4. Verificar summary, fetch_lyric_albums y referencia en fetch_track_lyrics_detail
        summ = get_lyrics_library_summary(db_path=db_path)
        assert summ["albums_analyzed"] == 1
        assert summ["albums_eligible"] == 1

        albs = fetch_lyric_albums(query="Concept", db_path=db_path)
        assert albs["total"] == 1
        alb0 = albs["items"][0]
        assert alb0["cohesion_score"] == 0.91
        assert alb0["narrative_type"] == "story_concept"
        assert "segundo acto" in alb0["full_story"]
        assert len(alb0["story_acts"]) == 2
        assert alb0["story_acts"][0]["act_title"] == "Acto I: Descenso Nocturno"
        assert len(alb0["tracks"][0]["role_in_album"]) > 300
        assert alb0["secondary_macro_theme_id"] == 12

        # Validar re-análisis individual bajo demanda (analyze_single_album) y búsqueda en full_story
        albs_by_lore = fetch_lyric_albums(query="ciudad silenciosa", db_path=db_path)
        assert albs_by_lore["total"] == 1
        orig_res_single = llm_svc._resolve_backend_and_model_with_url
        orig_ol_single = llm_svc._call_ollama_chat
        try:
            llm_svc._resolve_backend_and_model_with_url = lambda b="auto", m=None: ("ollama", "qwen-single-alb", "http://127.0.0.1:11434")
            llm_svc._call_ollama_chat = _mock_album_llm
            single_alb = llm_svc.AlbumLyricsLLMOrchestrator(db_path=db_path).analyze_single_album(
                album_id=alb0["id"],
                backend="ollama",
            )
            assert single_alb is not None
            assert single_alb["id"] == alb0["id"]
            assert single_alb["llm_model"] == "qwen-single-alb"
            assert single_alb["narrative_type"] == "story_concept"
            assert len(single_alb["story_acts"]) == 2
        finally:
            llm_svc._resolve_backend_and_model_with_url = orig_res_single
            llm_svc._call_ollama_chat = orig_ol_single
        assert alb0["total_scrobbles"] == 30
        assert alb0["played_tracks_count"] == 2
        assert alb0["listen_coverage_pct"] == 66.7
        assert len(alb0["tracks"]) == 3
        assert alb0["tracks"][0]["user_play_count"] == 18
        assert alb0["tracks"][2]["user_play_count"] == 0
        assert alb0["tracks"][1]["role_in_album"].startswith("Nudo introspectivo")

        det102 = fetch_track_lyrics_detail(102, db_path=db_path)
        assert det102 is not None and det102["album_profile"] is not None
        assert det102["album_profile"]["album_name"] == "Concept LP"
        assert det102["album_profile"]["track_order"] == 2
        assert "espejo roto" in det102["album_profile"]["role_in_album"]

        # 5. Verificar perfil conceptual de álbum + scrobbles y roles vía get_entity_profile_and_stats
        b_alb = _get_rag_bundle(db_path=db_path)
        tb_alb = LibraryAgentToolbox(b_alb, db_path=db_path)
        prof_alb = tb_alb.tool_get_entity_profile_and_stats({"entity_type": "album", "entity_name": "Concept LP"})
        assert prof_alb["found"] is True
        assert prof_alb["total_scrobbles"] == 30
        assert prof_alb["album_concept_profiles"]
        assert "Trilogía sobre el descenso a la sombra interior" in prof_alb["album_concept_profiles"][0]["concept_summary"]
        assert any(t["role_in_album"] for t in prof_alb["representative_tracks"])
        prof_global = tb_alb.tool_get_entity_profile_and_stats({"entity_type": "global"})
        assert prof_global["total_scrobbles"] >= 30

        # 6. Verificar rutas FastAPI /api/lyrics/albums y clear_lyrics_database
        orig_fetch_albums = backend_main.fetch_lyric_albums
        try:
            backend_main.fetch_lyric_albums = lambda **kw: fetch_lyric_albums(**kw, db_path=db_path)
            client = TestClient(backend_main.app)
            resp = client.get("/api/lyrics/albums?q=Concept")
            assert resp.status_code == 200
            body = resp.json()
            assert body["total"] == 1
            assert body["items"][0]["album_name"] == "Concept LP"
            assert body["items"][0]["total_scrobbles"] == 30
            assert body["items"][0]["tracks"][0]["user_play_count"] == 18

            resp_st = client.get("/api/lyrics/albums/llm/status")
            assert resp_st.status_code == 200
        finally:
            backend_main.fetch_lyric_albums = orig_fetch_albums

        # 7. Verificar que las sugerencias dinámicas incorporan los perfiles de álbumes y scrobbles conjuntos
        with llm_svc._SUGGESTION_HISTORY_LOCK:
            llm_svc._RECENT_SUGGESTION_KEYS.clear()
            llm_svc._RECENT_SUGGESTION_FAMILIES.clear()
        sugg_batches = [
            llm_svc.generate_initial_chat_suggestions(count=6, db_path=db_path)["questions"]
            for _ in range(8)
        ]
        all_suggs_txt = " || ".join(q for batch in sugg_batches for q in batch)
        assert "Concept LP" in all_suggs_txt
        assert "30" in all_suggs_txt

        clear_lyrics_database(db_path=db_path)
        assert fetch_lyric_albums(db_path=db_path)["total"] == 0


def test_rag_genre_filtering_coherence_and_poetic_ranking() -> None:
    """Valida filtrado estricto por género, coherencia artista-género, ranking poético y desambiguación."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_genre_rag.db"
        init_db(db_path)

        tracks = [
            # Artistas genuinos de Dance (alta y baja densidad poética, más variante remix a deduplicar)
            (1, "Daft Punk", "Instant Crush", "Random Access Memories", "Dance", 111.0, 1, 0.72, "Love and lonely shadows in the night", "Rebeldía y Crítica Social", 1),
            (2, "Daft Punk", "Digital Love", "Discovery", "Dance", 125.0, 4, 0.65, "Dreaming of dancing together tonight", "Fiesta y Hedonismo", 1),
            (3, "Benny Benassi", "Cinema (Skrillex Remix)", "Cinema", "Dance", 150.0, 1, 0.75, "You are my cinema watching you forever", "Amor y Romance", 1),
            (4, "Benny Benassi", "Cinema (LUCA LUSH Flip)", "Cinema Flip", "Dance", 148.0, 1, 0.70, "You are my cinema watching you forever", "Amor y Romance", 1),
            (5, "Pendulum", "Crush", "Immersion", "Electro", 174.0, 9, 0.68, "Crushed under the weight of broken memories", "Salud Mental y Trauma", 0),
            (6, "Pendulum", "Sound of You", "Sound of You", "Dance", 176.0, 2, 0.66, "Echoes of losing you in the dark", "Desamor y Ruptura", 0),
            # Banda de Rock/Metal con mayoría Rock pero 1 pista aislada mal etiquetada como Dance (debe excluirse por coherencia)
            (7, "Korn", "Freak on a Leash", "Follow the Leader", "Rock", 104.0, 9, 0.70, "Feeling like a freak on a leash", "Salud Mental y Trauma", 0),
            (8, "Korn", "Blind", "Korn", "Rock", 98.0, 14, 0.60, "Are you ready to face the rage", "Ira, Violencia y Guerra", 0),
            (9, "Korn", "Falling Away from Me", "Issues", "Rock", 102.0, 9, 0.65, "Beating me down inside the dark", "Salud Mental y Trauma", 0),
            (15, "Korn", "Got the Life", "Follow the Leader", "Rock", 118.0, 5, 0.62, "Looking for something inside my mind", "Introspección e Identidad", 0),
            (10, "Korn", "Bleeding Out", "The Path of Totality", "Dance", 140.0, 9, 0.90, "Bleeding out all my pain tonight", "Salud Mental y Trauma", 0),
            # Rock con palabra 'dance' en título/letra (NO debe colarse en consulta de género Dance)
            (11, "Fall Out Boy", "Dance, Dance", "From Under the Cork Tree", "Rock", 215.0, 4, 0.88, "Dance, dance we are falling apart to half time", "Fiesta y Hedonismo", 0),
            (12, "Fall Out Boy", "Sugar We're Goin Down", "From Under the Cork Tree", "Rock", 162.0, 1, 0.74, "Am I more than you bargained for yet", "Amor y Romance", 1),
            # Colisión Death Metal vs banda Death
            (13, "Death", "Leprosy", "Leprosy", "Metal", 159.0, 15, 0.72, "Body decaying without hope or mercy", "Muerte, Duelo y Tragedia", 0),
            (14, "Rivers of Nihil", "Epoch of Emptiness", "The Work", "Death Metal", 130.0, 13, 0.84, "Silence across an empty existential horizon", "Existencialismo y Nihilismo", 0),
        ]
        with get_db_connection(db_path) as conn:
            for tid, artist, title, album, genre, bpm, mid, poet, lyrics, _mname, mode in tracks:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 'f.flac', 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, ?, 2022,
                        0, 'A minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        ?, '{}', '{}',
                        '2026-11-19T12:00:00Z', '2026-11-19T12:00:00Z'
                    );
                    """,
                    (
                        tid, f"E:/Test/{tid}.flac", f"h_{tid}",
                        title, artist, album, genre,
                        json.dumps({"bpm": bpm, "rms_energy_mean": 0.24, "tonal_mode": mode}),
                    ),
                )
            conn.commit()

        for tid, artist, title, _album, genre, _bpm, mid, poet, lyrics, _mname, _mode in tracks:
            save_track_lyrics_atomic(
                track_id=tid, lyrics_status="found", source="local_txt",
                language="en", is_synced=0, plain_lyrics=lyrics, db_path=db_path,
            )
            save_track_lyrics_llm_atomic(
                track_id=tid,
                llm_model="test-model",
                macro_theme_id=mid,
                sub_topics=["Profundidad", genre],
                summary=f"Tema de {artist}: {lyrics}",
                emotional_tone="Intenso",
                lyric_valence=-0.2 if mid in (2, 9, 13, 14, 15) else 0.4,
                poetic_density=poet,
                key_quote=lyrics,
                embedding=compute_lyric_embedding(f"{llm_svc.MACRO_THEME_BY_ID[mid]['name']} {lyrics}"),
                db_path=db_path,
            )

        b_gen = _get_rag_bundle(db_path=db_path)
        tb_gen = LibraryAgentToolbox(b_gen, db_path=db_path)

        # 1. Género Dance + orden poético (excluye Fall Out Boy Rock y Korn por coherencia de género)
        res_dance = tb_gen.tool_search_tracks_hybrid({"genres": ["Dance"], "sort_by": "most_poetic", "limit": 20})
        matched_artists = {m["artist"] for m in res_dance["tracks"]}
        assert "Fall Out Boy" not in matched_artists
        assert "Korn" not in matched_artists
        assert {"Daft Punk", "Benny Benassi", "Pendulum"}.issubset(matched_artists)

        # 2. Género Dance rápido (>140 BPM)
        res_dance_fast = tb_gen.tool_search_tracks_hybrid({"genres": ["Dance"], "bpm_range": [140, 300], "limit": 20})
        assert res_dance_fast["tracks"]
        assert all(m["bpm"] >= 140.0 for m in res_dance_fast["tracks"])
        assert all(m["artist"] != "Fall Out Boy" for m in res_dance_fast["tracks"])

        # 3. Desambiguación Death Metal vs banda Death vs canción "Dance, Dance"
        res_dm = tb_gen.tool_search_tracks_hybrid({"genres": ["Death Metal"], "limit": 10})
        assert [t["track_id"] for t in res_dm["tracks"]] == [14]

        prof_death = tb_gen.tool_get_entity_profile_and_stats({"entity_type": "artist", "entity_name": "Death"})
        assert [t["track_id"] for t in prof_death["representative_tracks"]] == [13]

        ent_fob = tb_gen.tool_resolve_library_entities({"artists": ["Fall Out Boy"], "tracks": ["Dance, Dance"]})
        assert any(t["track_id"] == 11 for t in ent_fob["tracks"])

        # 4. Comparativa multi-género (Dance vs Rock) vía compare_library_entities
        res_comp = tb_gen.tool_compare_library_entities({"entity_type": "genre", "entity_names": ["Dance", "Rock"]})
        assert len(res_comp["profiles"]) == 2
        assert {p["name"] for p in res_comp["profiles"]} == {"Dance", "Rock"}
        assert len(res_comp["pairwise_similarities"]) == 1


def test_adaptive_rag_context_and_homonymous_albums() -> None:
    """Valida contexto RAG adaptativo (resúmenes sin letra, fallback pending, >40 pistas, lupa, presupuesto) y álbumes homónimos."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_adaptive_rag.db"
        init_db(db_path)

        # 1. Desambiguación de álbumes homónimos (Deftones)
        deftones_tracks = [
            (1, "Deftones", "7 Words", "Adrenaline", "Nu Metal", 1995, 138.0, 14, "Rabia juvenil y rechazo social."),
            (2, "Deftones", "My Own Summer", "Around the Fur", "Nu Metal", 1997, 136.0, 14, "Tensión nocturna y hostilidad."),
            (3, "Deftones", "Minerva", "Deftones", "Alternative Metal", 2003, 122.0, 9, "Cuidado emocional en medio de la angustia."),
            (4, "Deftones", "Hexagram", "Deftones", "Alternative Metal", 2003, 145.0, 9, "Adoración caótica y colapso emocional."),
            (5, "Deftones", "Digital Bath", "White Pony", "Alternative Metal", 2000, 114.0, 13, "Imagen eléctrica onírica y distancia."),
        ]
        with get_db_connection(db_path) as conn:
            for tid, artist, title, album, genre, year, bpm, _mid, _summ in deftones_tracks:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 'f.flac', 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, ?, ?,
                        0, 'C minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        ?, '{}', '{}',
                        '2026-11-19T12:00:00Z', '2026-11-19T12:00:00Z'
                    );
                    """,
                    (
                        tid, f"E:/Test/def_{tid}.flac", f"hd_{tid}",
                        title, artist, album, genre, year,
                        json.dumps({"bpm": bpm, "rms_energy_mean": 0.25, "tonal_mode": 0}),
                    ),
                )
            conn.commit()

        for tid, _artist, title, _album, _genre, _year, _bpm, mid, summ in deftones_tracks:
            plain = f"Verso representativo de {title}\nSegunda línea intensa de {title}"
            save_track_lyrics_atomic(
                track_id=tid, lyrics_status="found", source="local_txt",
                language="en", is_synced=0, plain_lyrics=plain, db_path=db_path,
            )
            save_track_lyrics_llm_atomic(
                track_id=tid,
                llm_model="test-model",
                macro_theme_id=mid,
                sub_topics=["Tensión", "Atmósfera"],
                summary=summ,
                emotional_tone="Intenso",
                lyric_valence=-0.45,
                poetic_density=0.72,
                key_quote=f"Verso representativo de {title}",
                embedding=compute_lyric_embedding(f"{summ} {plain}"),
                db_path=db_path,
            )

        b_def = _get_rag_bundle(db_path=db_path)
        tb_def = LibraryAgentToolbox(b_def, db_path=db_path)
        prof_def = tb_def.tool_get_entity_profile_and_stats({"entity_type": "artist", "entity_name": "Deftones"})
        assert {m["album"] for m in prof_def["representative_tracks"]} == {
            "Adrenaline", "Around the Fur", "Deftones", "White Pony"
        }
        hom_res = tb_def.tool_search_tracks_hybrid({"artists": ["Deftones"], "albums": ["Deftones"], "limit": 5})
        assert all(t["album"] == "Deftones" for t in hom_res["tracks"])

    # 2. Contexto adaptativo con 65 pistas en 5 álbumes (55 analizadas + 10 pending)
    with tempfile.TemporaryDirectory() as tmpdir2:
        db_path2 = Path(tmpdir2) / "test_band65.db"
        init_db(db_path2)

        with get_db_connection(db_path2) as conn:
            for idx in range(1, 66):
                alb_num = (idx - 1) // 13 + 1
                year = 2000 + alb_num * 3
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 'f.flac', 'E:/Test', 1024, ?,
                        'FLAC', ?, 'BandTest', ?, 'Alt Rock', ?,
                        0, 'A minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        ?, '{}', '{}',
                        '2026-11-19T12:00:00Z', '2026-11-19T12:00:00Z'
                    );
                    """,
                    (
                        idx, f"E:/Test/bt_{idx}.flac", f"hbt_{idx}",
                        f"Song {idx:02d}", f"Album {alb_num}", year,
                        json.dumps({"bpm": 110.0 + (idx % 30), "rms_energy_mean": 0.22, "tonal_mode": 0}),
                    ),
                )
            conn.commit()

        for idx in range(1, 66):
            is_analyzed = idx <= 55
            marker = "SENTINEL_RAW_ANALYZED" if is_analyzed else "SENTINEL_RAW_PENDING"
            plain = (
                f"{marker} line one for Song {idx:02d} exploring shadows and echoes\n"
                f"Second line of Song {idx:02d} in the midnight city\n"
            )
            save_track_lyrics_atomic(
                track_id=idx, lyrics_status="found", source="local_txt",
                language="en", is_synced=0, plain_lyrics=plain, db_path=db_path2,
            )
            if is_analyzed:
                summ = f"Resumen estructurado de la canción {idx:02d} sobre conflicto y memoria."
                save_track_lyrics_llm_atomic(
                    track_id=idx,
                    llm_model="test-model",
                    macro_theme_id=5,
                    sub_topics=["Memoria", "Sombra"],
                    summary=summ,
                    emotional_tone="Introspectivo",
                    lyric_valence=-0.25,
                    poetic_density=0.70,
                    key_quote=f"Echoes of Song {idx:02d}",
                    embedding=compute_lyric_embedding(f"{summ} {plain}"),
                    db_path=db_path2,
                )

        b_bt = _get_rag_bundle(db_path=db_path2)
        tb_bt = LibraryAgentToolbox(b_bt, db_path=db_path2, top_k=40)
        prof_bt = tb_bt.tool_get_entity_profile_and_stats({"entity_type": "artist", "entity_name": "BandTest"})
        assert prof_bt["found"] is True
        assert prof_bt["track_count"] == 65
        assert prof_bt["analyzed_lyrics_count"] == 55

        # Lupa literal sobre versos: recupera plain_lyrics íntegros vía get_full_track_lyrics
        full_bt = tb_bt.tool_get_full_track_lyrics({"track_ids": [1, 60]})
        assert len(full_bt["tracks"]) == 2
        assert "SENTINEL_RAW_ANALYZED" in full_bt["tracks"][0]["plain_lyrics"]
        assert "SENTINEL_RAW_PENDING" in full_bt["tracks"][1]["plain_lyrics"]

        # Respeta top_k pequeño en build_matched_outputs()
        tb_small = LibraryAgentToolbox(b_bt, db_path=db_path2, top_k=5)
        tb_small.tool_search_tracks_hybrid({"artists": ["BandTest"], "limit": 20})
        m_tracks, m_ids = tb_small.build_matched_outputs()
        assert len(m_tracks) <= 5
        assert len(m_ids) >= 5


def test_rag_listening_profile_multihop_and_steps() -> None:
    """Valida pasos RAG en 1-Hop/Multi-Hop y flujo Last.fm -> 0 reproducciones en el agente."""
    # Escenario completo con perfil de escucha en Last.fm (Salud Mental / modo menor) y pistas a 0
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_listening_profile_mh.db"
        init_db(db_path)

        tracks_spec = [
            # Top reproducidas (Salud Mental y Trauma = 9, modo menor = 0)
            (1, "ArtA", "Top 1", "Echoes", "Alt Rock", 2020, 92.0, 0, 45, 9, ["Ansiedad y Pánico", "Depresión y Fragilidad"], "Angustia nocturna y cicatrices internas.", "Melancólico", -0.72, "Shadows inside my mind keep screaming"),
            (2, "ArtB", "Top 2", "Fracture", "Darkwave", 2021, 96.0, 0, 32, 9, ["Depresión y Fragilidad", "Trauma"], "Recuerdos dolorosos y aislamiento emocional.", "Opresivo", -0.68, "Broken mirrors reflect a heavy trauma"),
            (3, "ArtC", "Top 3", "Silent Ache", "Post-Rock", 2019, 88.0, 0, 24, 9, ["Ansiedad y Pánico"], "Miedo persistente y fragilidad mental.", "Sombrío", -0.65, "Breathing through the quiet panic"),
            # Pistas con 0 reproducciones AFINES (Salud Mental y Trauma = 9, modo menor = 0)
            (4, "ArtD", "Zero 1", "Hollow Days", "Indie Dark", 2022, 94.0, 0, 0, 9, ["Ansiedad y Pánico", "Depresión y Fragilidad"], "Ansiedad profunda y heridas emocionales sin sanar.", "Melancólico", -0.70, "Heavy silence over the hollow mind"),
            (5, "ArtE", "Zero 2", "Glass Nerves", "Synthwave", 2023, 98.0, 0, 0, 9, ["Depresión y Fragilidad"], "Fragilidad emocional en noches de insomnio.", "Opresivo", -0.62, "Fragile nerves shaking under cold rain"),
            # Pistas con 0 reproducciones DIVERGENTES (Fiesta y Noche = 4, modo mayor = 1)
            (6, "ArtF", "Party Zero 1", "Neon Club", "Dance", 2023, 134.0, 1, 0, 4, ["Noche de Club", "Baile y Euforia"], "Euforia de pista de baile hasta el amanecer.", "Eufórico", 0.85, "Hands up dancing under neon lights"),
            (7, "ArtG", "Party Zero 2", "Summer Beat", "Pop", 2024, 128.0, 1, 0, 4, ["Baile y Euforia"], "Celebración veraniega y alegría festiva.", "Luminoso", 0.80, "Sunshine party every single night"),
        ]

        with get_db_connection(db_path) as conn:
            for tid, artist, title, album, genre, year, bpm, tmode, plays, *_rest in tracks_spec:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        user_play_count, analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 'f.flac', 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, ?, ?,
                        0, ?, 0,
                        'COMPLETED', 'NORMAL', 2,
                        ?, '{}', '{}',
                        ?, '2026-11-19T12:00:00Z', '2026-11-19T12:00:00Z'
                    );
                    """,
                    (
                        tid,
                        f"E:/Test/lp_{tid}.flac",
                        f"hlp_{tid}",
                        title,
                        artist,
                        album,
                        genre,
                        year,
                        "C minor" if tmode == 0 else "C major",
                        json.dumps({"bpm": bpm, "rms_energy_mean": 0.18, "tonal_mode": tmode}),
                        plays,
                    ),
                )
            conn.commit()

        for tid, _artist, _title, _album, _genre, _year, _bpm, _tmode, _plays, mid, subs, summ, tone, val, quote in tracks_spec:
            plain = f"{summ}\n{quote}\n"
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="local_txt",
                language="en",
                is_synced=0,
                plain_lyrics=plain,
                db_path=db_path,
            )
            emb = compute_lyric_embedding(f"{llm_svc.MACRO_THEME_BY_ID[mid]['name']} {' '.join(subs)} {summ} {quote}")
            save_track_lyrics_llm_atomic(
                track_id=tid,
                llm_model="test-model",
                macro_theme_id=mid,
                sub_topics=subs,
                summary=summ,
                emotional_tone=tone,
                lyric_valence=val,
                poetic_density=0.72,
                key_quote=quote,
                embedding=emb,
                db_path=db_path,
            )

        b_lp = _get_rag_bundle(db_path=db_path)
        tb_lp = LibraryAgentToolbox(b_lp, db_path=db_path)

        # 2A. Búsqueda directa de pistas sin reproducir con temas oscuros
        res_direct = tb_lp.tool_search_tracks_hybrid({
            "only_unplayed": True,
            "lyric_query": "ansiedad depresión pánico sombra oscuro",
            "limit": 10,
        })
        assert res_direct["tracks"]
        assert all(m["user_play_count"] == 0 for m in res_direct["tracks"])

        # 2B. Flujo Multi-Hop Last.fm -> recomendación sin reproducir vía find_similar_or_contrasting_music
        res_played = tb_lp.tool_search_tracks_hybrid({"min_play_count": 1, "sort_by": "most_played", "limit": 3})
        seed_ids = [t["track_id"] for t in res_played["tracks"]]
        assert set(seed_ids).issubset({1, 2, 3})

        res_unplayed_sim = tb_lp.tool_find_similar_or_contrasting_music({
            "seed_track_ids": seed_ids,
            "similarity_dimension": "lyrics",
            "only_unplayed": True,
            "exclude_seed_artists": False,
            "limit": 4,
        })
        assert len(res_unplayed_sim["tracks"]) == 4
        assert all(m["user_play_count"] == 0 for m in res_unplayed_sim["tracks"])
        assert res_unplayed_sim["tracks"][0]["track_id"] in (4, 5)

        # 2C. Streaming SSE multi-herramienta (stream_query_lyrics_chatbot) con _stream_llm_turn_with_tools mockeado
        orig_resolve = llm_svc._resolve_backend_and_model_with_url
        orig_stream = agent_svc._stream_llm_turn_with_tools

        async def _mock_stream_turns(messages, base_url, model_name, tools, max_tokens, num_ctx, async_client):
            if len(messages) <= 2:
                yield {
                    "kind": "turn_end",
                    "content": "",
                    "tool_calls": [{
                        "id": "tc_s1",
                        "type": "function",
                        "function": {
                            "name": "search_tracks_hybrid",
                            "arguments": json.dumps({"only_unplayed": True, "lyric_query": "oscuridad ansiedad"}),
                        },
                    }],
                    "finish_reason": "tool_calls",
                }
            else:
                yield {"kind": "delta", "content": "Te recomiendo "}
                yield {"kind": "delta", "content": "**Zero 1** (0 escuchas)."}
                yield {
                    "kind": "turn_end",
                    "content": "Te recomiendo **Zero 1** (0 escuchas).",
                    "tool_calls": [],
                    "finish_reason": "stop",
                }

        async def _collect_sse() -> list[tuple[str, dict]]:
            events: list[tuple[str, dict]] = []
            async for raw in llm_svc.stream_query_lyrics_chatbot(
                query="¿Qué pistas con 0 reproducciones tienen letras oscuras?",
                backend="ollama",
                db_path=db_path,
            ):
                ev_name = ""
                ev_data = {}
                for line in raw.strip().splitlines():
                    if line.startswith("event:"):
                        ev_name = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        ev_data = json.loads(line.split(":", 1)[1].strip())
                if ev_name:
                    events.append((ev_name, ev_data))
            return events

        try:
            llm_svc._resolve_backend_and_model_with_url = lambda *a, **kw: ("ollama", "qwen/qwen3.5-9b", "http://127.0.0.1:1234/v1")
            agent_svc._stream_llm_turn_with_tools = _mock_stream_turns
            sse_events = asyncio.run(_collect_sse())
            meta_evs = [d for name, d in sse_events if name == "meta"]
            delta_evs = [d for name, d in sse_events if name == "delta"]
            done_ev = next(d for name, d in sse_events if name == "done")
            assert len(meta_evs) >= 2  # Meta inicial + meta actualizada tras ejecutar herramienta
            assert "".join(d["content"] for d in delta_evs) == "Te recomiendo **Zero 1** (0 escuchas)."
            assert all(m["user_play_count"] == 0 for m in done_ev["matched_tracks"])
            assert any("Síntesis final" in st for st in done_ev["retrieval_steps"])
        finally:
            llm_svc._resolve_backend_and_model_with_url = orig_resolve
            agent_svc._stream_llm_turn_with_tools = orig_stream


def test_album_timing_predictor_global_normalization() -> None:
    """Verifica el predictor acumulado global unificado para pistas IA y álbumes IA."""
    import time

    # 1. Media aritmética global acumulada exacta sobre duraciones variables (sin EMA ni peso por pistas)
    durations = [6.0, 12.0, 9.0, 15.0, 8.0, 10.0, 14.0, 6.0]
    predictor = llm_svc._CumulativeTimingPredictor(len(durations))
    for idx, dt in enumerate(durations, start=1):
        predictor.record(dt, succeeded=True)
        eff_avg, eta, overall_avg = predictor.estimate()
        assert eff_avg is not None and eta is not None and overall_avg is not None
        expected_avg = sum(durations[:idx]) / idx
        remaining = len(durations) - idx
        assert abs(overall_avg - expected_avg) < 1e-6
        assert abs(eff_avg - expected_avg) < 1e-6
        assert abs(eta - remaining * expected_avg) < 1e-6

    final_avg, final_eta, final_overall = predictor.estimate()
    expected_mean = sum(durations) / len(durations)
    assert final_eta == 0.0
    assert final_overall is not None and final_avg is not None
    assert abs(final_overall - expected_mean) < 1e-6
    assert abs(final_avg - final_overall) < 1e-6

    # 2. Errores (timeout 240s o fallo rápido 0.02s) no deben distorsionar estimaciones exitosas ni fallar en k=1
    err_pred = llm_svc._CumulativeTimingPredictor(12)
    err_pred.record(0.02, succeeded=False)
    e_avg0, e_eta0, e_ov0 = err_pred.estimate()
    assert e_avg0 is not None and e_eta0 is not None and e_ov0 is not None
    assert e_eta0 > 0.0

    ok_durations = [10.0, 12.0, 14.0, 8.0, 11.0, 13.0, 9.0]
    for dt in ok_durations:
        err_pred.record(dt, succeeded=True)
    snap_avg, snap_eta, snap_ov = err_pred.estimate()
    err_pred.record(240.0, succeeded=False)
    err_pred.record(0.02, succeeded=False)
    after_avg, after_eta, after_ov = err_pred.estimate()
    assert after_avg is not None and after_eta is not None and after_ov is not None and snap_ov is not None
    assert abs(after_ov - snap_ov) < 1e-6
    assert abs(after_avg - snap_ov) < 1e-6
    assert abs(after_eta - 2 * snap_ov) < 1e-6

    # 3. Integración end-to-end con LyricsLLMOrchestrator (Pistas IA) y AlbumLyricsLLMOrchestrator (Álbumes IA)
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_album_timing.db"
        init_db(db_path)
        lyrics_seed = []
        with get_db_connection(db_path) as conn:
            tid = 1
            for alb_idx, n_tr in enumerate([2, 5, 3], start=1):
                for tr_i in range(1, n_tr + 1):
                    conn.execute(
                        """
                        INSERT INTO tracks (
                            id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                            format, title, artist, album, genre, year,
                            is_instrumental, musical_key, is_live,
                            status, preset_analyzed, preset_level,
                            scalar_metrics_json, stats_metrics_json, external_metadata_json,
                            analyzed_at, updated_at
                        ) VALUES (
                            ?, ?, ?, 'E:/Test', 1024, ?,
                            'FLAC', ?, ?, ?, 'Rock', 2024,
                            0, 'C major', 0,
                            'COMPLETED', 'NORMAL', 2,
                            '{"bpm": 120.0, "tonal_mode": 1}', '{}', '{}',
                            '2026-11-19T12:00:00Z', '2026-11-19T12:00:00Z'
                        );
                        """,
                        (
                            tid,
                            f"E:/Test/a{alb_idx}_{tr_i}.flac",
                            f"{tr_i:02d} - Track {tr_i}.flac",
                            f"ht_{tid}",
                            f"Track {tr_i}",
                            f"Artist {alb_idx}",
                            f"Album {alb_idx}",
                        ),
                    )
                    lyrics_seed.append(
                        (tid, f"Verse {tr_i} of album {alb_idx} with unique motif {tid} stars")
                    )
                    tid += 1
            conn.commit()
        for tid, lyr_txt in lyrics_seed:
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="local_txt",
                language="en",
                is_synced=0,
                plain_lyrics=lyr_txt,
                db_path=db_path,
            )

        orig_resolve = llm_svc._resolve_backend_and_model_with_url
        orig_ollama = llm_svc._call_ollama_chat
        orig_unload = llm_svc._unload_ollama_model
        orig_emb = llm_svc.compute_lyric_embedding
        orig_stanza_emb = llm_svc.compute_lyric_stanza_embeddings
        try:
            llm_svc._resolve_backend_and_model_with_url = lambda b="auto", m=None: ("ollama", "qwen-test", "http://127.0.0.1:11434")
            llm_svc._unload_ollama_model = lambda *a, **kw: True
            llm_svc.compute_lyric_embedding = lambda *a, **kw: None
            llm_svc.compute_lyric_stanza_embeddings = lambda *a, **kw: ([], [])

            def _mock_track(messages, base_url, model_name, expect_json=True, max_tokens=1500, client=None, meta=None):
                time.sleep(0.015)
                return json.dumps(
                    {
                        "macro_theme_id": 1,
                        "sub_topics": ["Identidad Nocturna"],
                        "summary": "Pista de prueba.",
                        "emotional_tone": "Introspectivo",
                        "lyric_valence": 0.1,
                        "poetic_density": 0.7,
                        "key_quote": "Estrellas",
                    }
                )

            llm_svc._call_ollama_chat = _mock_track
            track_orch = llm_svc.LyricsLLMOrchestrator(db_path=db_path)
            track_orch.start(limit=10, backend="ollama", auto_cluster_topics=False)
            for _ in range(600):
                st_trk = track_orch.get_status()
                if not st_trk["is_running"]:
                    break
                time.sleep(0.05)
            st_trk_final = track_orch.get_status()
            assert st_trk_final["phase"] == "completed", f"Estado inesperado: {st_trk_final}"
            assert st_trk_final["analyzed"] == 10
            assert st_trk_final["eta_seconds"] == 0.0
            assert st_trk_final["overall_avg_query_seconds"] is not None and st_trk_final["overall_avg_query_seconds"] > 0
            assert st_trk_final["avg_query_seconds"] == st_trk_final["overall_avg_query_seconds"]

            def _mock_alb(messages, base_url, model_name, expect_json=True, max_tokens=1500, client=None, meta=None):
                time.sleep(0.02)
                return json.dumps(
                    {
                        "macro_theme_id": 5,
                        "secondary_macro_theme_id": None,
                        "sub_topics": ["Identidad Nocturna"],
                        "concept_summary": "Álbum de prueba.",
                        "narrative_arc": "Arco de prueba.",
                        "emotional_progression": "Constante",
                        "recurring_motifs": ["estrellas"],
                        "dominant_tone": "Introspectivo",
                        "album_valence": 0.1,
                        "cohesion_score": 0.8,
                        "track_roles": [],
                    }
                )

            llm_svc._call_ollama_chat = _mock_alb
            orch = llm_svc.AlbumLyricsLLMOrchestrator(db_path=db_path)
            orch.start(limit=10, backend="ollama")
            for _ in range(120):
                st = orch.get_status()
                if not st["is_running"]:
                    break
                time.sleep(0.03)
            st_final = orch.get_status()
            assert st_final["phase"] == "completed"
            assert st_final["analyzed"] == 3
            assert st_final["eta_seconds"] == 0.0
            assert st_final["overall_avg_query_seconds"] is not None and st_final["overall_avg_query_seconds"] > 0
            assert st_final["avg_query_seconds"] == st_final["overall_avg_query_seconds"]
        finally:
            llm_svc._resolve_backend_and_model_with_url = orig_resolve
            llm_svc._call_ollama_chat = orig_ollama
            llm_svc._unload_ollama_model = orig_unload
            llm_svc.compute_lyric_embedding = orig_emb
            llm_svc.compute_lyric_stanza_embeddings = orig_stanza_emb


def test_acoustic_intensity_dynamic_remaster_and_camelot_mode() -> None:
    """Valida reconstrucción de dinámica/P90, intensidad independiente del loudness y formato Camelot explícito."""
    from database import fetch_all_analyzed_lyrics_for_rag

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_dynamic_remaster.db"
        init_db(db_path)

        # P1: Remaster dinámico de metal progresivo (RMS medio bajo 0.108, picos P90 ~0.2355, DR 27.2 dB, modo Mayor 5B)
        # P2: Pasaje explosivo del mismo álbum (RMS 0.182, DR 8.0 dB, Crest 14.0 dB, 5.7 atq/s, modo Menor 8A)
        # P3: Tema acústico realmente suave (RMS 0.055, DR 12.0 dB, 1.2 atq/s, 74 BPM, centroid 1200 Hz, modo Mayor 7B)
        rows_spec = [
            (
                10,
                "E:/Test/ottw1.flac",
                "Slice the Cake",
                "The Exile, Pt. 1",
                "Odyssey to the West (2023 Remaster)",
                "Metal",
                2016,
                "5B",
                "D# major",
                {
                    "bpm": 143.0,
                    "tonal_mode": 1,
                    "rms_energy_mean": 0.108,
                    "rms_energy_p90_p10_spread": 0.2252,
                    "dynamic_range_db": 27.207,
                    "crest_factor_db": 16.6,
                    "lufs_integrated_approx": -17.7,
                    "onset_density_per_sec": 4.4,
                    "spectral_centroid_mean": 2295.0,
                    "spectral_centroid_p90": 3790.0,
                    "zero_crossing_rate_mean": 0.055,
                    "meter_complexity": 0.35,
                    "duration_sec": 340.0,
                },
                "It pains me so, the visions torment amidst my fears and sins",
            ),
            (
                11,
                "E:/Test/ottw2.flac",
                "Slice the Cake",
                "Stone and Silver, Pt. 2",
                "Odyssey to the West (2023 Remaster)",
                "Metal",
                2016,
                "8A",
                "A minor",
                {
                    "bpm": 165.0,
                    "tonal_mode": 0,
                    "rms_energy_mean": 0.182,
                    "rms_energy_p90_p10_spread": 0.168,
                    "dynamic_range_db": 8.0,
                    "crest_factor_db": 14.0,
                    "lufs_integrated_approx": -14.9,
                    "onset_density_per_sec": 5.7,
                    "spectral_centroid_mean": 2880.0,
                    "spectral_centroid_p90": 4200.0,
                    "zero_crossing_rate_mean": 0.068,
                    "meter_complexity": 0.42,
                    "duration_sec": 290.0,
                },
                "Beneath the mountain of madness the horned god speaks",
            ),
            (
                12,
                "E:/Test/soft1.flac",
                "Gentle Folk",
                "Quiet Hearth",
                "Whispered Tales",
                "Folk",
                2021,
                "7B",
                "F major",
                {
                    "bpm": 74.0,
                    "tonal_mode": 1,
                    "rms_energy_mean": 0.055,
                    "rms_energy_p90_p10_spread": 0.048,
                    "dynamic_range_db": 12.0,
                    "crest_factor_db": 11.5,
                    "lufs_integrated_approx": -23.5,
                    "onset_density_per_sec": 1.2,
                    "spectral_centroid_mean": 1200.0,
                    "spectral_centroid_p90": 1800.0,
                    "zero_crossing_rate_mean": 0.028,
                    "meter_complexity": 0.10,
                    "duration_sec": 210.0,
                },
                "Soft candlelight falls across the quiet winter room",
            ),
        ]

        with get_db_connection(db_path) as conn:
            for tid, fp, art, tit, alb, gen, yr, cam, mkey, sm, _lyr in rows_spec:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year, camelot_code, musical_key,
                        is_instrumental, is_live, status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 't.flac', 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, ?, ?, ?, ?,
                        0, 0, 'COMPLETED', 'DEEP', 3,
                        ?, '{}', '{}',
                        '2026-11-20T12:00:00Z', '2026-11-20T12:00:00Z'
                    );
                    """,
                    (tid, fp, f"hash_{tid}", tit, art, alb, gen, yr, cam, mkey, json.dumps(sm)),
                )
            conn.commit()

        for tid, _fp, _art, _tit, _alb, _gen, _yr, _cam, _mkey, _sm, lyr in rows_spec:
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="lrclib",
                language="en",
                is_synced=0,
                plain_lyrics=lyr,
                db_path=db_path,
            )
            save_track_lyrics_llm_atomic(
                track_id=tid,
                llm_model="Qwen/Qwen3.5-9B",
                macro_theme_id=13 if tid != 12 else 1,
                sub_topics=["Exilio y Redención"] if tid != 12 else ["Hogar"],
                summary="Viaje intenso y catártico." if tid != 12 else "Canción folk serena.",
                emotional_tone="Épico" if tid != 12 else "Sereno",
                lyric_valence=-0.45 if tid != 12 else 0.40,
                poetic_density=0.92 if tid != 12 else 0.55,
                key_quote=lyr,
                embedding=compute_lyric_embedding(lyr),
                db_path=db_path,
            )

        corpus = fetch_all_analyzed_lyrics_for_rag(db_path=db_path)
        by_id = {int(c["id"]): c for c in corpus}
        p1, p2, p3 = by_id[10], by_id[11], by_id[12]

        # 1. Reconstrucción de rms_energy_p90 y métricas dinámicas
        assert p1["rms_energy_p90"] is not None and abs(p1["rms_energy_p90"] - 0.2355) < 0.002
        assert p1["dynamic_range_db"] == 27.207
        assert p1["crest_factor_db"] == 16.6
        assert p1["lufs_integrated_approx"] == -17.7
        assert p1["onset_density_per_sec"] == 4.4
        assert p1["spectral_centroid_p90"] == 3790.0
        assert p1["zero_crossing_rate_mean"] == 0.055

        # 2. Intensidad acústica y filtros de energía / dinámica en el agente
        i1 = llm_svc._compute_acoustic_intensity(p1)
        i2 = llm_svc._compute_acoustic_intensity(p2)
        i3 = llm_svc._compute_acoustic_intensity(p3)
        assert i1 is not None and i1 >= 0.70, f"P1 intensity too low: {i1}"
        assert i2 is not None and i2 >= 0.85, f"P2 intensity too low: {i2}"
        assert i3 is not None and i3 <= 0.40, f"P3 intensity too high: {i3}"

        b_rem = _get_rag_bundle(db_path=db_path)
        tb_rem = LibraryAgentToolbox(b_rem, db_path=db_path)
        high_res = tb_rem.tool_search_tracks_hybrid({"energy_range": [0.70, 1.0], "limit": 10})
        high_ids = {t["track_id"] for t in high_res["tracks"]}
        assert high_ids == {10, 11}, high_ids
        low_res = tb_rem.tool_search_tracks_hybrid({"energy_range": [0.0, 0.56], "limit": 10})
        low_ids = {t["track_id"] for t in low_res["tracks"]}
        assert low_ids == {12}, low_ids

        # 3. Estadísticas globales enriquecidas y formato explícito Camelot (Mayor)/(Menor)
        prof_stc = tb_rem.tool_get_entity_profile_and_stats(
            {"entity_type": "artist", "entity_name": "Slice the Cake"}
        )
        assert prof_stc["found"] is True
        assert prof_stc["avg_dynamic_range_db"] == 17.6
        assert prof_stc["avg_intensity"] is not None and prof_stc["avg_intensity"] >= 0.75
        cams = {t["track_id"]: t["camelot"] for t in prof_stc["representative_tracks"]}
        assert cams[10] == "5B (Mayor)"
        assert cams[11] == "8A (Menor)"

        # 4. Reglas de interpretación acústica y Camelot en system_prompt del agente
        sys_prompt = agent_svc._build_agent_system_prompt(b_rem, active_galaxy_count=0)
        assert "RMS/LUFS" in sys_prompt
        assert "DR alto" in sys_prompt
        assert "'A' es siempre modo Menor y 'B' es siempre modo Mayor" in sys_prompt


def test_album_fetch_no_upfront_disk_io_and_lazy_tag_order() -> None:
    """Regresión: fetch_albums_for_lyrics_llm no toca disco, maneja tie-breaks en album_lyric_tracks y ordena por tags de forma perezosa con caché SQLite."""
    import threading
    import time
    import database as db_mod
    from database import (
        fetch_albums_for_lyrics_llm,
        fetch_lyric_albums,
        save_album_lyrics_llm_atomic,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_album_lazy_tags.db"
        init_db(db_path)

        with get_db_connection(db_path) as conn:
            # Álbum 1: pendiente, nombres sin prefijo numérico para forzar orden por tag (track_number invertido en tags)
            # Álbum 2: ya analizado con tie-break (feat. Guest) en album_lyric_tracks
            rows = [
                (201, "E:/NoTrack/Artist - Alpha Song.flac", "Artist - Alpha Song.flac", "Alpha Song", "Lazy Band", "Reverse Order LP", "Metal", 2024),
                (202, "E:/NoTrack/Artist - Beta Song.flac", "Artist - Beta Song.flac", "Beta Song", "Lazy Band", "Reverse Order LP", "Metal", 2024),
                (203, "E:/NoTrack/Artist - Gamma Song.flac", "Artist - Gamma Song.flac", "Gamma Song", "Lazy Band", "Reverse Order LP", "Metal", 2024),
                (301, "E:/Analyzed/Dup Band - Intro.flac", "Dup Band - Intro.flac", "Intro", "Dup Band", "TieBreak LP", "Rock", 2023),
                (302, "E:/Analyzed/Dup Band - Anthem (feat. Guest).flac", "Dup Band - Anthem (feat. Guest).flac", "Anthem (feat. Guest)", "Dup Band", "TieBreak LP", "Rock", 2023),
                (303, "E:/Analyzed/Dup Band - Anthem.flac", "Dup Band - Anthem.flac", "Anthem", "Dup Band", "TieBreak LP", "Rock", 2023),
            ]
            for tid, fpath, fname, title, artist, album, genre, yr in rows:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, ?, 'E:/Test', 2048, ?,
                        'FLAC', ?, ?, ?, ?, ?,
                        0, 'E minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        '{"bpm": 120.0, "tonal_mode": 0}', '{}', '{}',
                        '2026-11-17T12:00:00Z', '2026-11-17T12:00:00Z'
                    );
                    """,
                    (tid, fpath, fname, f"h_{tid}", title, artist, album, genre, yr),
                )
            conn.commit()

        lyrics_rows = {
            201: "Alpha lyrics dark forest shadows burning bright in the silent night",
            202: "Beta lyrics rising mountains winds of freedom across the endless sky",
            203: "Gamma lyrics final embers fading softly into dawn horizon light",
            301: "Intro lyrics opening the story beneath the neon streetlights",
            302: "Anthem lyrics same chorus shouting loud together until morning",
            303: "Anthem lyrics same chorus shouting loud together until morning",
        }
        for tid, lyr in lyrics_rows.items():
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="local_txt",
                language="en",
                is_synced=0,
                plain_lyrics=lyr,
                db_path=db_path,
            )

        # Guardar Álbum 2 como ya analizado enlazando la versión (feat. Guest) (302) como ocurría antes
        sig_dup = db_mod._compute_album_tracks_signature(
            [
                {"id": 301, "plain_lyrics": lyrics_rows[301]},
                {"id": 302, "plain_lyrics": lyrics_rows[302]},
            ]
        )
        save_album_lyrics_llm_atomic(
            artist_norm="dup band",
            album_norm="tiebreak lp",
            artist_name="Dup Band",
            album_name="TieBreak LP",
            year=2023,
            genre="Rock",
            llm_model="test-model",
            macro_theme_id=5,
            secondary_macro_theme_id=None,
            sub_topics=["Tema Previo"],
            concept_summary="Resumen previo.",
            narrative_arc="Arco previo.",
            emotional_progression="Estable",
            recurring_motifs=["luz"],
            dominant_tone="Reflexivo",
            album_valence=0.1,
            cohesion_score=0.8,
            tracks_signature=sig_dup,
            track_links=[
                {"track_id": 301, "track_order": 1, "role_in_album": "Intro"},
                {"track_id": 302, "track_order": 2, "role_in_album": "Anthem"},
            ],
            db_path=db_path,
        )

        # 1. fetch_albums_for_lyrics_llm NO debe leer archivos de disco ni para pendientes ni para analizados
        orig_read_tag = db_mod._read_disc_and_track_num_from_audio_file

        def _forbid_disk_read(file_path: str):
            raise AssertionError(f"must not read disk during fetch: {file_path}")

        db_mod._read_disc_and_track_num_from_audio_file = _forbid_disk_read
        try:
            cands = fetch_albums_for_lyrics_llm(limit=50, force=False, db_path=db_path)
            assert len(cands) == 1
            assert cands[0]["album_name"] == "Reverse Order LP"

            # Si cambian las letras de Álbum 2, debe volver a encolarse
            save_track_lyrics_atomic(
                track_id=301,
                lyrics_status="found",
                source="local_txt",
                language="en",
                is_synced=0,
                plain_lyrics=lyrics_rows[301] + " plus updated final verse",
                db_path=db_path,
            )
            cands_changed_lyrics = fetch_albums_for_lyrics_llm(limit=50, force=False, db_path=db_path)
            assert {c["album_name"] for c in cands_changed_lyrics} == {"Reverse Order LP", "TieBreak LP"}

            # Restaurar letra original de 301 para probar inserción de pista nueva
            save_track_lyrics_atomic(
                track_id=301,
                lyrics_status="found",
                source="local_txt",
                language="en",
                is_synced=0,
                plain_lyrics=lyrics_rows[301],
                db_path=db_path,
            )
            assert [c["album_name"] for c in fetch_albums_for_lyrics_llm(limit=50, force=False, db_path=db_path)] == ["Reverse Order LP"]

            with get_db_connection(db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        304, 'E:/Analyzed/Dup Band - Outro.flac', 'Dup Band - Outro.flac', 'E:/Test', 2048, 'h_304',
                        'FLAC', 'Outro', 'Dup Band', 'TieBreak LP', 'Rock', 2023,
                        0, 'E minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        '{"bpm": 115.0, "tonal_mode": 0}', '{}', '{}',
                        '2026-11-17T12:00:00Z', '2026-11-17T12:00:00Z'
                    );
                    """
                )
                conn.commit()
            save_track_lyrics_atomic(
                track_id=304,
                lyrics_status="found",
                source="local_txt",
                language="en",
                is_synced=0,
                plain_lyrics="Outro lyrics closing the journey softly in the evening rain",
                db_path=db_path,
            )
            cands_added_track = fetch_albums_for_lyrics_llm(limit=50, force=False, db_path=db_path)
            assert {c["album_name"] for c in cands_added_track} == {"Reverse Order LP", "TieBreak LP"}

            # Dejar solo Reverse Order LP pendiente para la prueba de orquestador
            with get_db_connection(db_path) as conn:
                conn.execute("DELETE FROM track_lyrics WHERE track_id = 304;")
                conn.execute("DELETE FROM tracks WHERE id = 304;")
                conn.commit()
        finally:
            db_mod._read_disc_and_track_num_from_audio_file = orig_read_tag

        # 2. Orquestador debe resolver tags de forma perezosa solo para Reverse Order LP, persistirlos en SQLite y enviar en orden real
        tag_calls = []
        reverse_tags = {
            "E:/NoTrack/Artist - Alpha Song.flac": (1, 3),
            "E:/NoTrack/Artist - Beta Song.flac": (1, 2),
            "E:/NoTrack/Artist - Gamma Song.flac": (1, 1),
        }

        def _mock_tag_reader(file_path: str):
            tag_calls.append(file_path)
            return reverse_tags.get(file_path)

        orig_resolve = llm_svc._resolve_backend_and_model_with_url
        orig_ollama = llm_svc._call_ollama_chat
        orig_unload = llm_svc._unload_ollama_model
        captured_prompts = []

        try:
            db_mod._read_disc_and_track_num_from_audio_file = _mock_tag_reader
            llm_svc._resolve_backend_and_model_with_url = lambda b="auto", m=None: ("ollama", "qwen-test", "http://127.0.0.1:1234")
            llm_svc._unload_ollama_model = lambda *a, **kw: True

            def _mock_llm(messages, base_url, model_name, expect_json=True, max_tokens=1500, client=None, meta=None):
                captured_prompts.append(messages[-1]["content"])
                return json.dumps(
                    {
                        "macro_theme_id": 12,
                        "secondary_macro_theme_id": None,
                        "sub_topics": ["Tránsito Nocturno", "Amanecer"],
                        "concept_summary": "Arco de noche a amanecer.",
                        "narrative_arc": "Empieza en Gamma, pasa por Beta y cierra en Alpha.",
                        "emotional_progression": "De tensión a calma",
                        "recurring_motifs": ["noche", "luz"],
                        "dominant_tone": "Evocador",
                        "album_valence": 0.25,
                        "cohesion_score": 0.88,
                        "track_roles": [
                            {"track_id": 203, "role_in_album": "Apertura"},
                            {"track_id": 202, "role_in_album": "Desarrollo"},
                            {"track_id": 201, "role_in_album": "Cierre"},
                        ],
                    },
                    ensure_ascii=False,
                )

            llm_svc._call_ollama_chat = _mock_llm
            orch = llm_svc.AlbumLyricsLLMOrchestrator(db_path=db_path)
            orch.start(limit=20, backend="ollama")
            for _ in range(100):
                st = orch.get_status()
                if not st["is_running"]:
                    break
                time.sleep(0.05)

            st_final = orch.get_status()
            assert st_final["phase"] == "completed"
            assert st_final["analyzed"] == 1
            assert len(tag_calls) == 3
            assert len(captured_prompts) == 1

            prompt_txt = captured_prompts[0]
            pos_gamma = prompt_txt.find("track_id=203")
            pos_beta = prompt_txt.find("track_id=202")
            pos_alpha = prompt_txt.find("track_id=201")
            assert 0 < pos_gamma < pos_beta < pos_alpha

            # Verificar caché persistida en tracks y orden guardado en album_lyric_tracks
            with get_db_connection(db_path) as conn:
                cached_rows = {
                    int(r["id"]): (r["disc_number"], r["track_number"])
                    for r in conn.execute("SELECT id, disc_number, track_number FROM tracks WHERE id IN (201, 202, 203);").fetchall()
                }
            assert cached_rows == {201: (1, 3), 202: (1, 2), 203: (1, 1)}

            alb_res = fetch_lyric_albums(query="Reverse Order", db_path=db_path)["items"][0]
            assert [t["track_id"] for t in alb_res["tracks"]] == [203, 202, 201]

            # 3. En re-ejecución forzada, NO debe volver a leer disco porque disc_number/track_number ya están cacheados
            tag_calls.clear()
            captured_prompts.clear()
            orch.start(limit=20, backend="ollama", force=True, artist="Lazy Band", album="Reverse Order LP")
            for _ in range(100):
                st = orch.get_status()
                if not st["is_running"]:
                    break
                time.sleep(0.05)
            assert orch.get_status()["phase"] == "completed"
            assert len(tag_calls) == 0
            assert len(captured_prompts) == 1

            # 4. stop() durante preparación debe terminar limpiamente en phase == "stopped" sin llamar al LLM
            captured_prompts.clear()
            prep_entered = threading.Event()
            release_prep = threading.Event()
            orig_fetch_in_svc = llm_svc.fetch_albums_for_lyrics_llm

            def _blocking_fetch(*args, **kwargs):
                prep_entered.set()
                release_prep.wait(timeout=5.0)
                return orig_fetch_in_svc(*args, **kwargs)

            llm_svc.fetch_albums_for_lyrics_llm = _blocking_fetch
            try:
                orch.start(limit=20, backend="ollama", force=True)
                assert prep_entered.wait(timeout=2.0)
                orch.stop()
                release_prep.set()
                for _ in range(100):
                    st = orch.get_status()
                    if not st["is_running"]:
                        break
                    time.sleep(0.05)
                st_stopped = orch.get_status()
                assert st_stopped["phase"] == "stopped"
                assert len(captured_prompts) == 0
            finally:
                llm_svc.fetch_albums_for_lyrics_llm = orig_fetch_in_svc
        finally:
            db_mod._read_disc_and_track_num_from_audio_file = orig_read_tag
            llm_svc._resolve_backend_and_model_with_url = orig_resolve
            llm_svc._call_ollama_chat = orig_ollama
            llm_svc._unload_ollama_model = orig_unload


def test_lyrics_database_and_albums_sorting() -> None:
    """Valida ordenación server-side (ASC/DESC, diacríticos ES, nulos al final) en pistas y álbumes."""
    from database import (
        fetch_lyric_albums,
        save_album_lyrics_llm_atomic,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_sorting.db"
        init_db(db_path)

        # Sembrar 5 pistas con diversidad en escuchas, Plex stars, macro-tema, sub-temas (con tildes), fechas y métricas
        # Pista 1: 40 escuchas, 4.5★, Amor y Romance (id=1), sub-tema "Éxito financiero", 2022, BPM 130, dur 240
        # Pista 2: 10 escuchas, 5.0★, Ira/Violencia (id=14), sub-tema "Abandono", 2019, BPM 95, dur 180
        # Pista 3: 80 escuchas, 0.0★ (sin valorar), Adicciones (id=16), sub-tema "existencia", 2024, BPM 150, dur 300
        # Pista 4: 25 escuchas, 3.0★, Desamor (id=2), sub-tema "", sin año/última escucha/valencia/bpm
        # Pista 5: 5 escuchas, 2.0★, Amor y Romance (id=1), sub-tema "culpa profunda", 2020, BPM 110, dur 210
        tracks_seed = [
            (
                1, "E:/Sort/a1_1.flac", "Zeta Song", "Beto", "Album Uno", 2022,
                '{"bpm": 130.0, "duration_sec": 240.0}', 40, 4.5, "2026-11-18T10:00:00Z",
                1, ["Éxito financiero", "Ambición"], 0.65, 0.45,
            ),
            (
                2, "E:/Sort/a2_1.flac", "Alfa Song", "Ángel", "Album Dos", 2019,
                '{"bpm": 95.0, "duration_sec": 180.0}', 10, 5.0, "2026-11-19T12:00:00Z",
                14, ["Abandono", "Rabia"], -0.80, 0.90,
            ),
            (
                3, "E:/Sort/a1_2.flac", "Épico Tema", "Beto", "Album Uno", 2024,
                '{"bpm": 150.0, "duration_sec": 300.0}', 80, 0.0, "2026-11-15T08:00:00Z",
                16, ["existencia", "Caos"], -0.20, 0.70,
            ),
            (
                4, "E:/Sort/a3_1.flac", "Medio Tema", "Carlos", "Album Tres", None,
                '{"bpm": 0.0, "duration_sec": 0.0}', 25, 3.0, None,
                2, [], None, None,
            ),
            (
                5, "E:/Sort/a2_2.flac", "Beta Song", "Ángel", "Album Dos", 2020,
                '{"bpm": 110.0, "duration_sec": 210.0}', 5, 2.0, "2026-11-10T09:00:00Z",
                1, ["culpa profunda"], 0.15, 0.25,
            ),
        ]

        with get_db_connection(db_path) as conn:
            for (
                tid, fpath, title, artist, album, yr, sm_json,
                plays, rating, last_played,
                _mt, _subs, _val, _poet,
            ) in tracks_seed:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        user_play_count, user_rating, last_played_at,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 'track.flac', 'E:/Sort', 2048, ?,
                        'FLAC', ?, ?, ?, 'Rock', ?,
                        0, 'C minor', 0,
                        ?, ?, ?,
                        'COMPLETED', 'NORMAL', 2,
                        ?, '{}', '{}',
                        '2026-11-19T12:00:00Z', '2026-11-19T12:00:00Z'
                    );
                    """,
                    (
                        tid, fpath, f"h_{tid}", title, artist, album, yr,
                        plays, rating, last_played, sm_json,
                    ),
                )
            conn.commit()

        for (
            tid, _fp, title, _ar, _alb, _yr, _sm, _pl, _rt, _lp,
            mt_id, subs, val, poet,
        ) in tracks_seed:
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="local_txt",
                language="es",
                is_synced=0,
                plain_lyrics=f"Letra completa de prueba para la pista {title} número {tid}.",
                db_path=db_path,
            )
            save_track_lyrics_llm_atomic(
                track_id=tid,
                llm_model="test-sort",
                macro_theme_id=mt_id,
                sub_topics=subs,
                summary=f"Resumen {tid}",
                emotional_tone="Intenso",
                lyric_valence=val if val is not None else 0.0,
                poetic_density=poet if poet is not None else 0.5,
                key_quote=f"Cita {tid}",
                embedding=compute_lyric_embedding(f"Resumen {tid} {title}"),
                db_path=db_path,
            )

        # Forzar NULL explícito en lyric_valence / poetic_density para pista 4 (para probar NULLS LAST)
        with get_db_connection(db_path) as conn:
            conn.execute(
                "UPDATE track_lyrics SET lyric_valence = NULL, poetic_density = NULL WHERE track_id = 4;"
            )
            conn.commit()

        # --- Validación de pistas ---
        def _track_ids(sb: str, sd: str | None = None) -> list[int]:
            res = search_lyrics_database_tracks(
                status="analyzed", sort_by=sb, sort_dir=sd, limit=50, db_path=db_path
            )
            return [it["id"] for it in res["items"]]

        # Campos de telemetría devueltos en items
        by_plays_desc = search_lyrics_database_tracks(status="analyzed", sort_by="plays", db_path=db_path)["items"]
        assert [it["id"] for it in by_plays_desc] == [3, 1, 4, 2, 5]
        assert by_plays_desc[0]["user_play_count"] == 80
        assert by_plays_desc[1]["user_rating"] == 4.5
        assert by_plays_desc[1]["last_played_at"] == "2026-11-18T10:00:00Z"
        assert _track_ids("plays", "asc") == [5, 2, 4, 1, 3]
        assert _track_ids("unknown_field") == [3, 1, 4, 2, 5]

        # Estrellas Plex: sin valorar (id=3) siempre al final en DESC y ASC
        assert _track_ids("rating", "desc") == [2, 1, 4, 5, 3]
        assert _track_ids("rating", "asc") == [5, 4, 1, 2, 3]

        # Filtro de estrellas Plex (min_rating / max_rating)
        def _rated_ids(min_r: float | None = None, max_r: float | None = None) -> list[int]:
            res = search_lyrics_database_tracks(
                status="analyzed",
                min_rating=min_r,
                max_rating=max_r,
                sort_by="rating",
                sort_dir="desc",
                limit=50,
                db_path=db_path,
            )
            return [it["id"] for it in res["items"]]

        assert _rated_ids(min_r=4.9) == [2]
        assert _rated_ids(min_r=4.0) == [2, 1]
        assert _rated_ids(min_r=4.0, max_r=4.89) == [1]
        assert _rated_ids(min_r=0.1) == [2, 1, 4, 5]
        assert _rated_ids(max_r=0.0) == [3]

        # Filtro de reproducciones Last.fm (min_plays / max_plays) y combinación con estrellas
        def _filtered_ids(
            min_r: float | None = None,
            max_r: float | None = None,
            min_p: int | None = None,
            max_p: int | None = None,
            sort_by: str = "plays",
        ) -> list[int]:
            res = search_lyrics_database_tracks(
                status="analyzed",
                min_rating=min_r,
                max_rating=max_r,
                min_plays=min_p,
                max_plays=max_p,
                sort_by=sort_by,
                sort_dir="desc",
                limit=50,
                db_path=db_path,
            )
            return [it["id"] for it in res["items"]]

        assert _filtered_ids(min_p=20) == [3, 1, 4]
        assert _filtered_ids(max_p=25) == [4, 2, 5]
        assert _filtered_ids(min_p=10, max_p=40) == [1, 4, 2]
        assert _filtered_ids(min_r=4.0, max_r=5.0, min_p=15) == [1]
        assert _filtered_ids(min_r=3.0, max_r=5.0, min_p=10, max_p=40, sort_by="rating") == [2, 1, 4]

        # Macro-tema (id=16 Adicciones, id=1 Amor, id=2 Desamor, id=14 Ira): tie-break entre id=1 (1 y 5) por sub-tema ASC ("culpa" < "exito")
        assert _track_ids("macro_theme", "asc") == [3, 5, 1, 4, 2]
        assert _track_ids("macro_theme", "desc") == [2, 4, 5, 1, 3]

        # Sub-tema con diacríticos ES ("Abandono" < "culpa profunda" < "existencia" < "Éxito financiero"; vacío id=4 al final)
        assert _track_ids("sub_topic", "asc") == [2, 5, 3, 1, 4]
        assert _track_ids("sub_topic", "desc") == [1, 3, 5, 2, 4]

        # Última escucha (nulo id=4 al final en ambos sentidos)
        assert _track_ids("last_played", "desc") == [2, 1, 3, 5, 4]
        assert _track_ids("last_played", "asc") == [5, 3, 1, 2, 4]

        # Valencia y densidad poética (NULL id=4 al final)
        assert _track_ids("valence", "desc") == [1, 5, 3, 2, 4]
        assert _track_ids("valence", "asc") == [2, 3, 5, 1, 4]
        assert _track_ids("poetic_density", "desc") == [2, 3, 1, 5, 4]
        assert _track_ids("poetic_density", "asc") == [5, 1, 3, 2, 4]

        # BPM, Año y Duración (0/NULL id=4 al final)
        assert _track_ids("bpm", "desc") == [3, 1, 5, 2, 4]
        assert _track_ids("bpm", "asc") == [2, 5, 1, 3, 4]
        assert _track_ids("year", "desc") == [3, 1, 5, 2, 4]
        assert _track_ids("year", "asc") == [2, 5, 1, 3, 4]
        assert _track_ids("duration", "desc") == [3, 1, 5, 2, 4]
        assert _track_ids("duration", "asc") == [2, 5, 1, 3, 4]

        # Artista ("Ángel" < "Beto" < "Carlos" con tildes normalizadas; desempate álbum ASC, título ASC) y Título ("Alfa" < "Beta" < "Épico" < "Medio" < "Zeta")
        assert _track_ids("artist", "asc") == [2, 5, 3, 1, 4]
        assert _track_ids("artist", "desc") == [4, 3, 1, 2, 5]
        assert _track_ids("title", "asc") == [2, 5, 3, 4, 1]
        assert _track_ids("title", "desc") == [1, 4, 3, 5, 2]

        # --- Sembrar 3 álbumes multi-pista para validar agregaciones y ordenación ---
        # Álbum 1 ("Album Uno", Beto, 2023): tracks 1 (40 plays, 4.5★) + 3 (80 plays, 0.0★) -> sum=120, avg_rating=4.5 (1/2), cov=100%, last=2026-11-18, MT=16, sub="Éxito"
        # Álbum 2 ("Álbum Dos", Ángel, 2020): tracks 2 (10 plays, 5.0★) + 5 (5 plays, 2.0★) -> sum=15, avg_rating=3.5 (2/2), cov=100%, last=2026-11-19, MT=1, sub="abandono"
        # Álbum 3 ("Zeta LP", Carlos, 2025): track 4 (25 plays, 3.0★) + track 6 (0 plays, 0.0★) -> sum=25, avg_rating=3.0 (1/2), cov=50%, last=None (Wait: track 4 & 6 have None), MT=2, sub="duelo"
        with get_db_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO tracks (
                    id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                    format, title, artist, album, genre, year,
                    is_instrumental, musical_key, is_live,
                    user_play_count, user_rating, last_played_at,
                    status, preset_analyzed, preset_level,
                    scalar_metrics_json, stats_metrics_json, external_metadata_json,
                    analyzed_at, updated_at
                ) VALUES (
                    6, 'E:/Sort/a3_2.flac', 'track.flac', 'E:/Sort', 2048, 'h_6',
                    'FLAC', 'Pista Seis', 'Carlos', 'Zeta LP', 'Rock', 2025,
                    0, 'C minor', 0,
                    0, 0.0, NULL,
                    'COMPLETED', 'NORMAL', 2,
                    '{"bpm": 100.0, "duration_sec": 190.0}', '{}', '{}',
                    '2026-11-19T12:00:00Z', '2026-11-19T12:00:00Z'
                );
                """
            )
            # Álbum 4 sin pistas valoradas ni escuchas ("Nulo LP", Zebra, sin año) para probar NULLS LAST en álbumes
            conn.execute(
                """
                INSERT INTO tracks (
                    id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                    format, title, artist, album, genre, year,
                    is_instrumental, musical_key, is_live,
                    user_play_count, user_rating, last_played_at,
                    status, preset_analyzed, preset_level,
                    scalar_metrics_json, stats_metrics_json, external_metadata_json,
                    analyzed_at, updated_at
                ) VALUES (
                    7, 'E:/Sort/a4_1.flac', 'track.flac', 'E:/Sort', 2048, 'h_7',
                    'FLAC', 'Pista Siete', 'Zebra', 'Nulo LP', 'Rock', NULL,
                    0, 'C minor', 0,
                    0, 0.0, NULL,
                    'COMPLETED', 'NORMAL', 2,
                    '{"bpm": 100.0, "duration_sec": 190.0}', '{}', '{}',
                    '2026-11-19T12:00:00Z', '2026-11-19T12:00:00Z'
                );
                """
            )
            conn.commit()

        alb1_id = save_album_lyrics_llm_atomic(
            artist_norm="beto", album_norm="album uno", artist_name="Beto", album_name="Album Uno",
            year=2023, genre="Rock", llm_model="test-sort",
            macro_theme_id=16, secondary_macro_theme_id=None,
            sub_topics=["Éxito", "Riesgo"], concept_summary="S1", narrative_arc="A1",
            emotional_progression="P1", recurring_motifs=[], dominant_tone="T1",
            album_valence=-0.4, cohesion_score=0.92, tracks_signature="sig1",
            track_links=[
                {"track_id": 1, "track_order": 1, "role_in_album": "Intro"},
                {"track_id": 3, "track_order": 2, "role_in_album": "Cierre"},
            ],
            db_path=db_path,
        )
        alb2_id = save_album_lyrics_llm_atomic(
            artist_norm="angel", album_norm="album dos", artist_name="Ángel", album_name="Álbum Dos",
            year=2020, genre="Rock", llm_model="test-sort",
            macro_theme_id=1, secondary_macro_theme_id=None,
            sub_topics=["abandono"], concept_summary="S2", narrative_arc="A2",
            emotional_progression="P2", recurring_motifs=[], dominant_tone="T2",
            album_valence=0.7, cohesion_score=0.65, tracks_signature="sig2",
            track_links=[
                {"track_id": 2, "track_order": 1, "role_in_album": "Parte 1"},
                {"track_id": 5, "track_order": 2, "role_in_album": "Parte 2"},
            ],
            db_path=db_path,
        )
        alb3_id = save_album_lyrics_llm_atomic(
            artist_norm="carlos", album_norm="zeta lp", artist_name="Carlos", album_name="Zeta LP",
            year=2025, genre="Rock", llm_model="test-sort",
            macro_theme_id=2, secondary_macro_theme_id=None,
            sub_topics=["duelo"], concept_summary="S3", narrative_arc="A3",
            emotional_progression="P3", recurring_motifs=[], dominant_tone="T3",
            album_valence=0.1, cohesion_score=0.80, tracks_signature="sig3",
            track_links=[
                {"track_id": 4, "track_order": 1, "role_in_album": "Única"},
                {"track_id": 6, "track_order": 2, "role_in_album": "Outro"},
            ],
            db_path=db_path,
        )
        alb4_id = save_album_lyrics_llm_atomic(
            artist_norm="zebra", album_norm="nulo lp", artist_name="Zebra", album_name="Nulo LP",
            year=None, genre="Rock", llm_model="test-sort",
            macro_theme_id=14, secondary_macro_theme_id=None,
            sub_topics=[], concept_summary="S4", narrative_arc="A4",
            emotional_progression="P4", recurring_motifs=[], dominant_tone="T4",
            album_valence=-0.9, cohesion_score=0.45, tracks_signature="sig4",
            track_links=[
                {"track_id": 7, "track_order": 1, "role_in_album": "Solo"},
            ],
            db_path=db_path,
        )

        def _album_ids(sb: str, sd: str | None = None) -> list[int]:
            res = fetch_lyric_albums(sort_by=sb, sort_dir=sd, limit=50, db_path=db_path)
            return [it["id"] for it in res["items"]]

        # Verificar sumatorio de escuchas y media Plex en payload
        albs_plays = fetch_lyric_albums(sort_by="plays", sort_dir="desc", db_path=db_path)["items"]
        assert [a["id"] for a in albs_plays] == [alb1_id, alb3_id, alb2_id, alb4_id]
        assert albs_plays[0]["total_scrobbles"] == 120
        assert albs_plays[0]["avg_rating"] == 4.5
        assert albs_plays[0]["rated_tracks_count"] == 1
        assert albs_plays[2]["avg_rating"] == 3.5
        assert albs_plays[2]["rated_tracks_count"] == 2
        assert albs_plays[3]["avg_rating"] is None
        assert albs_plays[3]["rated_tracks_count"] == 0

        assert _album_ids("plays", "asc") == [alb4_id, alb2_id, alb3_id, alb1_id]
        assert _album_ids("unknown_field") == [alb1_id, alb3_id, alb2_id, alb4_id]

        # Media estrellas Plex: alb1 (4.5) > alb2 (3.5) > alb3 (3.0); alb4 (sin valorar) al final siempre
        assert _album_ids("rating", "desc") == [alb1_id, alb2_id, alb3_id, alb4_id]
        assert _album_ids("rating", "asc") == [alb3_id, alb2_id, alb1_id, alb4_id]

        # Macro-tema (16 Adicciones, 1 Amor, 2 Desamor, 14 Ira)
        assert _album_ids("macro_theme", "asc") == [alb1_id, alb2_id, alb3_id, alb4_id]
        assert _album_ids("macro_theme", "desc") == [alb4_id, alb3_id, alb2_id, alb1_id]

        # Sub-tema ("abandono" < "duelo" < "Éxito"; vacío alb4 al final)
        assert _album_ids("sub_topic", "asc") == [alb2_id, alb3_id, alb1_id, alb4_id]
        assert _album_ids("sub_topic", "desc") == [alb1_id, alb3_id, alb2_id, alb4_id]

        # Cohesión y Valencia
        assert _album_ids("cohesion", "desc") == [alb1_id, alb3_id, alb2_id, alb4_id]
        assert _album_ids("cohesion", "asc") == [alb4_id, alb2_id, alb3_id, alb1_id]
        assert _album_ids("valence", "desc") == [alb2_id, alb3_id, alb1_id, alb4_id]
        assert _album_ids("valence", "asc") == [alb4_id, alb1_id, alb3_id, alb2_id]

        # Cobertura de escucha (%) (alb1 100% 120 plays, alb2 100% 15 plays, alb3 50%, alb4 0%)
        assert _album_ids("listen_coverage", "desc") == [alb1_id, alb2_id, alb3_id, alb4_id]
        assert _album_ids("listen_coverage", "asc") == [alb4_id, alb3_id, alb1_id, alb2_id]

        # Última escucha (alb2 2026-11-19 > alb1 2026-11-18; alb3 y alb4 nulos al final por plays DESC)
        assert _album_ids("last_played", "desc") == [alb2_id, alb1_id, alb3_id, alb4_id]
        assert _album_ids("last_played", "asc") == [alb1_id, alb2_id, alb3_id, alb4_id]

        # Nº de pistas y Año (nulo alb4 al final)
        assert _album_ids("track_count", "desc") == [alb3_id, alb1_id, alb2_id, alb4_id]
        assert _album_ids("track_count", "asc") == [alb4_id, alb3_id, alb1_id, alb2_id]
        assert _album_ids("year", "desc") == [alb3_id, alb1_id, alb2_id, alb4_id]
        assert _album_ids("year", "asc") == [alb2_id, alb1_id, alb3_id, alb4_id]

        # Artista ("Ángel" < "Beto" < "Carlos" < "Zebra") y Título ("Álbum Dos" < "Album Uno" < "Nulo LP" < "Zeta LP")
        assert _album_ids("artist", "asc") == [alb2_id, alb1_id, alb3_id, alb4_id]
        assert _album_ids("artist", "desc") == [alb4_id, alb3_id, alb1_id, alb2_id]
        assert _album_ids("title", "asc") == [alb2_id, alb1_id, alb4_id, alb3_id]
        assert _album_ids("title", "desc") == [alb3_id, alb4_id, alb1_id, alb2_id]

        # Filtros combinables en álbumes (avg_rating y total_scrobbles)
        def _album_filtered(
            min_r: float | None = None,
            max_r: float | None = None,
            min_p: int | None = None,
            max_p: int | None = None,
            sb: str = "plays",
        ) -> tuple[int, list[int]]:
            res = fetch_lyric_albums(
                min_rating=min_r,
                max_rating=max_r,
                min_plays=min_p,
                max_plays=max_p,
                sort_by=sb,
                sort_dir="desc",
                limit=50,
                db_path=db_path,
            )
            return int(res["total"]), [it["id"] for it in res["items"]]

        assert _album_filtered(min_r=3.5, sb="rating") == (2, [alb1_id, alb2_id])
        assert _album_filtered(min_r=3.0, max_r=4.0, sb="rating") == (2, [alb2_id, alb3_id])
        assert _album_filtered(max_r=0.0, sb="rating") == (1, [alb4_id])
        assert _album_filtered(min_p=20) == (2, [alb1_id, alb3_id])
        assert _album_filtered(min_p=15, max_p=100) == (2, [alb3_id, alb2_id])
        assert _album_filtered(min_p=0, max_p=0) == (1, [alb4_id])
        assert _album_filtered(min_r=3.0, max_r=4.0, min_p=20) == (1, [alb3_id])

        # --- Verificar endpoints FastAPI con sort_by y sort_dir ---
        orig_search = backend_main.search_lyrics_database_tracks
        orig_albums = backend_main.fetch_lyric_albums
        try:
            backend_main.search_lyrics_database_tracks = lambda **kw: search_lyrics_database_tracks(**kw, db_path=db_path)
            backend_main.fetch_lyric_albums = lambda **kw: fetch_lyric_albums(**kw, db_path=db_path)
            client = TestClient(backend_main.app)

            r_trk = client.get(
                "/api/lyrics/database/search",
                params={"status": "analyzed", "sort_by": "rating", "sort_dir": "desc"},
            )
            assert r_trk.status_code == 200, r_trk.text
            assert [it["id"] for it in r_trk.json()["items"]] == [2, 1, 4, 5, 3]
            assert r_trk.json()["items"][0]["user_rating"] == 5.0

            r_trk_5 = client.get(
                "/api/lyrics/database/search",
                params={"status": "analyzed", "min_rating": 4.9, "sort_by": "rating", "sort_dir": "desc"},
            )
            assert r_trk_5.status_code == 200, r_trk_5.text
            assert [it["id"] for it in r_trk_5.json()["items"]] == [2]

            r_trk_4plus = client.get(
                "/api/lyrics/database/search",
                params={"status": "analyzed", "min_rating": 4.0, "sort_by": "rating", "sort_dir": "desc"},
            )
            assert r_trk_4plus.status_code == 200, r_trk_4plus.text
            assert [it["id"] for it in r_trk_4plus.json()["items"]] == [2, 1]

            r_trk_4exact = client.get(
                "/api/lyrics/database/search",
                params={"status": "analyzed", "min_rating": 4.0, "max_rating": 4.89, "sort_by": "rating", "sort_dir": "desc"},
            )
            assert r_trk_4exact.status_code == 200, r_trk_4exact.text
            assert [it["id"] for it in r_trk_4exact.json()["items"]] == [1]

            r_trk_unrated = client.get(
                "/api/lyrics/database/search",
                params={"status": "analyzed", "max_rating": 0.0, "sort_by": "rating", "sort_dir": "desc"},
            )
            assert r_trk_unrated.status_code == 200, r_trk_unrated.text
            assert [it["id"] for it in r_trk_unrated.json()["items"]] == [3]

            r_trk_plays = client.get(
                "/api/lyrics/database/search",
                params={"status": "analyzed", "min_plays": 10, "max_plays": 40, "sort_by": "plays", "sort_dir": "desc"},
            )
            assert r_trk_plays.status_code == 200, r_trk_plays.text
            assert [it["id"] for it in r_trk_plays.json()["items"]] == [1, 4, 2]

            r_trk_combo = client.get(
                "/api/lyrics/database/search",
                params={
                    "status": "analyzed",
                    "min_rating": 4.0,
                    "max_rating": 5.0,
                    "min_plays": 15,
                    "max_plays": 60,
                    "sort_by": "plays",
                    "sort_dir": "desc",
                },
            )
            assert r_trk_combo.status_code == 200, r_trk_combo.text
            assert [it["id"] for it in r_trk_combo.json()["items"]] == [1]

            r_alb = client.get(
                "/api/lyrics/albums",
                params={"sort_by": "sub_topic", "sort_dir": "asc"},
            )
            assert r_alb.status_code == 200, r_alb.text
            assert [it["id"] for it in r_alb.json()["items"]] == [alb2_id, alb3_id, alb1_id, alb4_id]
            assert r_alb.json()["items"][2]["avg_rating"] == 4.5

            r_alb_filtered = client.get(
                "/api/lyrics/albums",
                params={
                    "min_rating": 3.0,
                    "max_rating": 4.0,
                    "min_plays": 15,
                    "max_plays": 100,
                    "sort_by": "plays",
                    "sort_dir": "desc",
                },
            )
            assert r_alb_filtered.status_code == 200, r_alb_filtered.text
            assert r_alb_filtered.json()["total"] == 2
            assert [it["id"] for it in r_alb_filtered.json()["items"]] == [alb3_id, alb2_id]

            r_alb_unrated = client.get(
                "/api/lyrics/albums",
                params={"max_rating": 0.0, "min_plays": 0, "max_plays": 0},
            )
            assert r_alb_unrated.status_code == 200, r_alb_unrated.text
            assert r_alb_unrated.json()["total"] == 1
            assert [it["id"] for it in r_alb_unrated.json()["items"]] == [alb4_id]
        finally:
            backend_main.search_lyrics_database_tracks = orig_search
            backend_main.fetch_lyric_albums = orig_albums


def test_dynamic_suggestions_and_acoustic_intents() -> None:
    """Valida cálculo de intensidad acústica y generación de nuevas familias dinámicas."""
    tr_explosive = {
        "rms_energy_mean": 0.12,
        "rms_energy_p90": 0.25,
        "dynamic_range_db": 21.0,
        "onset_density_per_sec": 4.4,
        "bpm": 148.0,
        "spectral_centroid_p90": 3700.0,
        "zero_crossing_rate_mean": 0.058,
    }
    tr_wall = {
        "rms_energy_mean": 0.28,
        "rms_energy_p90": 0.36,
        "dynamic_range_db": 5.0,
        "onset_density_per_sec": 5.8,
        "bpm": 168.0,
        "spectral_centroid_p90": 4100.0,
        "zero_crossing_rate_mean": 0.075,
    }
    i_exp = llm_svc._compute_acoustic_intensity(tr_explosive)
    i_wall = llm_svc._compute_acoustic_intensity(tr_wall)
    assert i_exp is not None and i_exp >= 0.70, i_exp
    assert i_wall is not None and i_wall >= 0.80, i_wall

    # 3. Generación de nuevas familias dinámicas/rítmicas y formato explícito Camelot (Mayor)/(Menor)
    import random

    random.seed(77)
    rng = np.random.default_rng(77)
    corpus = []
    emb_rows = []
    specs = []
    for k in range(4):
        specs.append((f"Wall Track {k+1}", "Dynamic Titan", "Compressed Mind", 2012, "Prog Metal", "8A", 0, 5.0, 0.28, 0.36, 5.8, 168.0, 3100.0, 0.075, 9, -0.45))
        specs.append((f"Sky Track {k+1}", "Dynamic Titan", "Expansive Sky", 2023, "Prog Metal", "5B", 1, 21.0, 0.12, 0.25, 4.4, 148.0, 2700.0, 0.058, 13, -0.38))
        specs.append((f"Crush {k+1}", "Wall Cracker", "Brickwall", 2019, "Metal", "8A", 0, 5.8, 0.29, 0.38, 5.9, 172.0, 3050.0, 0.072, 14, -0.52))
        specs.append((f"Horizon {k+1}", "Dynamic Voyager", "Open Plains", 2022, "Post-Metal", "5B", 1, 19.5, 0.13, 0.26, 4.5, 150.0, 2800.0, 0.060, 18, -0.30))
    for k in range(8):
        specs.append((f"Breeze {k+1}", "Quiet Horizon", "Soft Leaves", 2020, "Folk", "7B", 1, 11.0, 0.07, 0.10, 1.5, 78.0, 1400.0, 0.032, 2, 0.35))

    for idx, (tit, art, alb, yr, gen, cam, mode, dr, rms, p90, onset, bpm, cent, zcr, mid, val) in enumerate(specs, start=1):
        vec = rng.normal(size=(768,)).astype(np.float32)
        vec /= np.linalg.norm(vec)
        emb_rows.append(vec)
        corpus.append({
            "id": idx,
            "title": tit,
            "artist": art,
            "album": alb,
            "year": yr,
            "genre": gen,
            "language": "en",
            "tonal_mode": mode,
            "camelot_code": cam,
            "duration_sec": 240.0,
            "spectral_centroid_mean": cent,
            "spectral_centroid_p90": cent + 900.0,
            "zero_crossing_rate_mean": zcr,
            "bpm": bpm,
            "rms_energy_mean": rms,
            "rms_energy_p90": p90,
            "dynamic_range_db": dr,
            "crest_factor_db": 15.0 if dr > 15.0 else 9.0,
            "lufs_integrated_approx": -17.0 if dr > 15.0 else -11.0,
            "onset_density_per_sec": onset,
            "lyric_valence": val,
            "poetic_density": 0.78,
            "user_rating": 5.0 if idx % 3 == 0 else 0.0,
            "user_play_count": 20 if idx % 2 == 0 else 0,
            "emotional_tone": "Intenso" if mid != 2 else "Sereno",
            "sub_topics": ["exilio", "memoria"],
            "macro_theme_id": mid,
            "macro_theme_name": llm_svc.MACRO_THEME_BY_ID[mid]["name"],
            "key_quote": f"Into the storm number {idx}",
            "embedding": vec,
        })

    fake_bundle = {
        "corpus": corpus,
        "emb_matrix": np.vstack(emb_rows),
    }
    orig_get_bundle = llm_svc._get_rag_bundle
    try:
        llm_svc._get_rag_bundle = lambda db_path=None: fake_bundle
        with llm_svc._SUGGESTION_HISTORY_LOCK:
            llm_svc._RECENT_SUGGESTION_KEYS.clear()
            llm_svc._RECENT_SUGGESTION_FAMILIES.clear()

        collected: list[str] = []
        for _ in range(70):
            res = llm_svc.generate_initial_chat_suggestions(count=10)
            collected.extend(res["questions"])

        joined = "\n".join(collected)
        assert "Dynamic Titan" in joined and ("dinámica abierta" in joined or "contrastes dinámicos" in joined), joined
        assert "contrastes explosivos (>18 dB" in joined or "Muro de sonido denso y comprimido (<7 dB" in joined, joined
        assert "Densidad rítmica frenética (>5.5 ataques/s" in joined, joined
        assert "Camelot 8A (Menor)" in joined or "Camelot 5B (Mayor)" in joined, joined
        assert "Camelot 8A abundan" not in joined and "Camelot 5B abundan" not in joined, joined
    finally:
        llm_svc._get_rag_bundle = orig_get_bundle


def test_rag_artist_leading_article_unification() -> None:
    """Verifica unificación de variantes con artículo inicial (The/Los/Las/El/La) en catálogo y perfiles de álbum RAG."""
    from database import normalize_album_group_key, save_album_lyrics_llm_atomic

    synthetic_corpus = [
        {"id": 1, "artist": "The Black Eyed Peas", "album": "Elephunk", "title": "Where Is the Love?"},
        {"id": 2, "artist": "The Black Eyed Peas", "album": "THE E.N.D.", "title": "I Gotta Feeling"},
        {"id": 3, "artist": "The Black Eyed Peas", "album": "MASTERS OF THE SUN VOL. 1", "title": "BIG LOVE"},
        {"id": 4, "artist": "Black Eyed Peas", "album": "The Beginning (Deluxe)", "title": "Just Can't Get Enough"},
        {"id": 5, "artist": "Black Eyed Peas", "album": "Hey Mama", "title": "Hey Mama"},
        {"id": 6, "artist": "The Beatles", "album": "Abbey Road", "title": "Come Together"},
        {"id": 7, "artist": "The Cure", "album": "Disintegration", "title": "Lovesong"},
        {"id": 8, "artist": "The Well", "album": "Pagan Science", "title": "Black Eyed Gods"},
    ]
    artist_cat = llm_svc._build_field_catalog(
        synthetic_corpus,
        field="artist",
        norm_field="_artist_norm",
        merge_leading_article=True,
    )
    album_cat = llm_svc._build_field_catalog(
        synthetic_corpus,
        field="album",
        norm_field="_album_norm",
    )

    bep_entries = [e for e in artist_cat if "black eyed peas" in e["raw_norm_keys"]]
    assert len(bep_entries) == 1
    bep_entry = bep_entries[0]
    assert bep_entry["canonical"] == "The Black Eyed Peas"
    assert bep_entry["norm_key"] == "the black eyed peas"
    assert bep_entry["raw_norm_keys"] == {"the black eyed peas", "black eyed peas"}
    assert bep_entry["indices"] == [0, 1, 2, 3, 4]
    assert all(synthetic_corpus[i]["_artist_norm"] == "the black eyed peas" for i in range(5))

    tb_art = LibraryAgentToolbox({
        "corpus": synthetic_corpus,
        "artist_catalog": artist_cat,
        "album_catalog": album_cat,
    })
    res_bep = tb_art.tool_resolve_library_entities({"artists": ["Black Eyed Peas"]})
    assert len(res_bep["artists"]) == 1 and res_bep["artists"][0]["canonical"] == "The Black Eyed Peas"

    res_beatles = tb_art.tool_resolve_library_entities({"artists": ["Beatles"]})
    assert len(res_beatles["artists"]) == 1 and res_beatles["artists"][0]["canonical"] == "The Beatles"

    res_cure = tb_art.tool_resolve_library_entities({"artists": ["The Cure"]})
    assert len(res_cure["artists"]) == 1 and res_cure["artists"][0]["canonical"] == "The Cure"

    # End-to-end RAG en BD temporal con álbumes de "The Black Eyed Peas" y pistas sueltas de "Black Eyed Peas"
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_bep_unification.db"
        init_db(db_path)

        db_tracks = [
            (1, "The Black Eyed Peas", "Elephunk", 2003, "Where Is the Love?", "Hip Hop", 4, ["Crítica Social"], "Crítica social y llamado a la empatía.", "Reflexivo", 1),
            (2, "The Black Eyed Peas", "THE E.N.D.", 2009, "I Gotta Feeling", "Dance Pop", 4, ["Celebración"], "Euforia nocturna y fiesta colectiva.", "Eufórico", 1),
            (3, "The Black Eyed Peas", "MASTERS OF THE SUN VOL. 1", 2018, "BIG LOVE", "Hip Hop", 3, ["Conciencia Social"], "Denuncia política y esperanza comunitaria.", "Combativo", 1),
            (4, "Black Eyed Peas", "The Beginning (Deluxe)", 2010, "Just Can't Get Enough", "Dance Pop", 1, ["Adicción al amor"], "Obsesión romántica y euforia electrónica.", "Apasionado", 1),
            (5, "Black Eyed Peas", "Hey Mama", 2019, "Hey Mama", "Dance Pop", 4, ["Baile"], "Ritmo de pista de baile y celebración.", "Energético", 1),
            (6, "The Beatles", "Abbey Road", 1969, "Come Together", "Rock", 5, ["Surrealismo"], "Versos crípticos de unidad.", "Groovy", 1),
            (7, "The Cure", "Disintegration", 1989, "Lovesong", "Post-Punk", 1, ["Amor eterno"], "Declaración melancólica de amor constante.", "Melancólico", 1),
            (8, "The Well", "Pagan Science", 2016, "Black Eyed Gods", "Stoner Rock", 7, ["Misticismo"], "Oscuridad ritual y ocultismo.", "Sombrío", 1),
        ]
        with get_db_connection(db_path) as conn:
            for tid, artist, album, year, title, genre, mid, subs, summ, tone, _ in db_tracks:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 'f.flac', 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, ?, ?,
                        0, 'A minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        '{"bpm": 120.0, "rms_energy_mean": 0.22, "tonal_mode": 0}', '{}', '{}',
                        '2026-11-20T12:00:00Z', '2026-11-20T12:00:00Z'
                    );
                    """,
                    (tid, f"E:/Test/bep_{tid}.flac", f"hbep_{tid}", title, artist, album, genre, year),
                )
            conn.commit()

        for tid, artist, album, _yr, title, _g, mid, subs, summ, tone, _ in db_tracks:
            plain = f"{summ}\nLyrics line for {title} by {artist}\n"
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="local_txt",
                language="en",
                is_synced=0,
                plain_lyrics=plain,
                db_path=db_path,
            )
            save_track_lyrics_llm_atomic(
                track_id=tid,
                llm_model="test-model",
                macro_theme_id=mid,
                sub_topics=subs,
                summary=summ,
                emotional_tone=tone,
                lyric_valence=0.1,
                poetic_density=0.5,
                key_quote=f"Lyrics line for {title}",
                embedding=compute_lyric_embedding(f"{summ} {plain}"),
                db_path=db_path,
            )

        for tid, alb_name, yr, mid, summary_txt in [
            (1, "Elephunk", 2003, 4, "SENTINEL_AP_ELEPHUNK: transición del hip hop consciente al pop masivo."),
            (2, "THE E.N.D.", 2009, 4, "SENTINEL_AP_THE_END: electrónica futurista centrada en la fiesta."),
            (3, "MASTERS OF THE SUN VOL. 1", 2018, 3, "SENTINEL_AP_MASTERS: retorno al hip hop de crítica social."),
        ]:
            a_norm, alb_norm = normalize_album_group_key("The Black Eyed Peas", alb_name)
            save_album_lyrics_llm_atomic(
                artist_norm=a_norm,
                album_norm=alb_norm,
                artist_name="The Black Eyed Peas",
                album_name=alb_name,
                year=yr,
                genre="Hip Hop",
                llm_model="test-model",
                macro_theme_id=mid,
                secondary_macro_theme_id=None,
                sub_topics=["Evolución"],
                concept_summary=summary_txt,
                narrative_arc="Arco narrativo del álbum.",
                emotional_progression="Progresión del álbum.",
                recurring_motifs=["ritmo", "sociedad"],
                dominant_tone="Energético",
                album_valence=0.2,
                cohesion_score=0.85,
                tracks_signature=f"sig_{tid}",
                track_links=[{"track_id": tid, "track_order": 1, "role_in_album": "Pista central"}],
                embedding=compute_lyric_embedding(summary_txt),
                db_path=db_path,
            )

        captured_tool_msgs: list[str] = []
        orig_resolve = llm_svc._resolve_backend_and_model_with_url
        orig_agent = agent_svc._call_llm_with_tools_sync
        try:
            llm_svc._resolve_backend_and_model_with_url = lambda *a, **kw: ("ollama", "test-model", "http://127.0.0.1:1234/v1")

            def _mock_bep_agent(messages, base_url, model_name, tools, max_tokens, num_ctx, client):
                if len(messages) <= 2:
                    return (
                        "",
                        [{
                            "id": "tc_bep",
                            "type": "function",
                            "function": {
                                "name": "get_entity_profile_and_stats",
                                "arguments": json.dumps({"entity_type": "artist", "entity_name": "Black Eyed Peas"}),
                            },
                        }],
                        "tool_calls",
                    )
                captured_tool_msgs.append(messages[-1]["content"])
                return ("Síntesis discográfica unificada de The Black Eyed Peas.", [], "stop")

            agent_svc._call_llm_with_tools_sync = _mock_bep_agent

            res = query_lyrics_chatbot(
                query="cuales son los temas diferentes a lo largo de los albumes de la banda Black Eyed Peas?",
                backend="ollama",
                db_path=db_path,
            )
            assert set(res["matched_track_ids"]) == {1, 2, 3, 4, 5}, res["matched_track_ids"]
            assert len(captured_tool_msgs) == 1
            tool_out = captured_tool_msgs[0]
            assert "SENTINEL_AP_ELEPHUNK" in tool_out
            assert "SENTINEL_AP_THE_END" in tool_out
            assert "SENTINEL_AP_MASTERS" in tool_out
        finally:
            llm_svc._resolve_backend_and_model_with_url = orig_resolve
            agent_svc._call_llm_with_tools_sync = orig_agent

        # Detección real de backend (lmstudio vs ollama) y TTL anti-reconstrucción durante lote activo
        assert agent_svc.detect_llm_backend_label("http://127.0.0.1:1234/v1") == "lmstudio"
        assert agent_svc.detect_llm_backend_label("http://127.0.0.1:11434") == "ollama"

        b_batch_1 = _get_rag_bundle(db_path=db_path)
        prev_running = llm_svc.lyrics_llm_orchestrator._status.get("is_running", False)
        prev_paused = llm_svc.lyrics_llm_orchestrator._status.get("is_paused", False)
        try:
            llm_svc.lyrics_llm_orchestrator._status["is_running"] = True
            llm_svc.lyrics_llm_orchestrator._status["is_paused"] = False
            with get_db_connection(db_path) as conn:
                conn.execute(
                    "UPDATE track_lyrics SET llm_analyzed_at = '2099-01-01T00:00:00Z' WHERE track_id = 1;"
                )
                conn.commit()
            b_batch_2 = _get_rag_bundle(db_path=db_path)
            assert b_batch_2 is b_batch_1
        finally:
            llm_svc.lyrics_llm_orchestrator._status["is_running"] = prev_running
            llm_svc.lyrics_llm_orchestrator._status["is_paused"] = prev_paused
        b_batch_3 = _get_rag_bundle(db_path=db_path)
        assert b_batch_3 is not b_batch_1


def test_neural_rag_clap_and_reranker() -> None:
    """Valida Bi-Encoder E5 (768D ES/EN), Cross-Encoder Reranker (bge-reranker-v2-m3) y CLAP 512D centrado."""
    # 1. Similitud semántica multilingüe E5 768D
    q_es = neural_rag.encode_e5_query("canciones tristes sobre perder un amor bajo la lluvia")
    p_match_en = neural_rag.encode_e5_passages([
        "Heartbreak ballad | crying alone in the pouring rain after losing the one you love"
    ])[0]
    p_unrel_en = neural_rag.encode_e5_passages([
        "Summer beach party dancing tequila fiesta celebratory pop track"
    ])[0]
    assert q_es.shape == (768,)
    assert float(np.dot(q_es, p_match_en)) > float(np.dot(q_es, p_unrel_en))

    # 2. Cross-Encoder BAAI/bge-reranker-v2-m3
    scores = neural_rag.rerank_candidates(
        "rock progresivo sobre alienación y ansiedad existencial",
        [
            "Happy summer beach party and ice cream by the ocean",
            "Progressive metal about existential anxiety, alienation and modern isolation",
        ],
    )
    assert scores.shape == (2,)
    assert float(scores[1]) > float(scores[0]), scores

    # 3. CLAP 512D centrado + prototipos acústicos
    rng = np.random.default_rng(123)
    proto_metal = rng.normal(size=(512,)).astype(np.float32)
    proto_metal /= np.linalg.norm(proto_metal)
    proto_piano = -proto_metal

    items = []
    for i in range(10):
        is_metal = i < 5
        vec = (proto_metal if is_metal else proto_piano) + rng.normal(scale=0.05, size=(512,)).astype(np.float32)
        vec /= np.linalg.norm(vec)
        items.append({
            "id": i + 1,
            "title": f"Track {i+1}",
            "artist": "Band M" if is_metal else "Pianist P",
            "genre": "Heavy Metal" if is_metal else "Solo Piano",
            "external_tags": ["distorted guitars", "metal"] if is_metal else ["acoustic piano", "calm"],
            "emotional_tone": "Agresivo" if is_metal else "Tranquilo",
            "bpm": 158.0 if is_metal else 68.0,
            "rms_energy_mean": 0.28 if is_metal else 0.06,
            "spectral_centroid_mean": 3100.0 if is_metal else 1100.0,
            "harmonic_ratio": 0.45 if is_metal else 0.90,
            "percussive_ratio": 0.42 if is_metal else 0.08,
            "beat_stability": 0.85,
            "onset_density_per_sec": 4.8 if is_metal else 1.2,
            "dynamic_range_db": 9.0 if is_metal else 18.0,
            "vocal_score": 0.7 if is_metal else 0.1,
            "is_instrumental": not is_metal,
            "is_live": False,
            "clap_embedding": vec,
        })
    e5_mat = neural_rag.encode_e5_passages([f"{it['genre']} {it['emotional_tone']}" for it in items])
    clap_info = neural_rag.build_centered_clap_matrix_and_prototypes(items, e5_mat)
    assert clap_info["clap_matrix"].shape == (10, 512)
    assert bool(np.all(clap_info["clap_valid_mask"]))
    fake_bundle = {"corpus": items, "emb_matrix": e5_mat, **clap_info}
    ac_scores, ac_meta = neural_rag.score_acoustic_query(
        "piano tranquilo suave instrumental sin voz", fake_bundle
    )
    assert ac_meta["used_clap"] is True
    assert float(np.mean(ac_scores[5:])) > float(np.mean(ac_scores[:5]))

    # 4. Orchestrator.start() con servidor offline no lanza fallback heurístico y deja phase='error'
    with tempfile.TemporaryDirectory() as tmpdir_off:
        db_off = Path(tmpdir_off) / "offline.db"
        init_db(db_off)
        orig_probe = llm_svc.probe_local_llm_server
        try:
            llm_svc.probe_local_llm_server = lambda *a, **kw: (False, [], "http://127.0.0.1:1234/v1")
            orch_off = LyricsLLMOrchestrator(db_path=db_off)
            st_off = orch_off.start(limit=10, backend="ollama")
            assert st_off["is_running"] is False
            assert st_off["phase"] == "error"
            assert "LM Studio" in st_off["message"]
        finally:
            llm_svc.probe_local_llm_server = orig_probe


def test_topic_clustering_refinement_and_macro_rebalance():
    """Verifica fusión order-invariant/sinónimos en sub-temas y rebalanceo seguro de Macro #9."""
    from services.lyrics_llm_service import rebalance_overloaded_macro_themes

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "refine.db"
        init_db(db_path)

        with get_db_connection(db_path) as conn:
            now_iso = "2026-11-21T00:00:00Z"
            for i, title in enumerate(["Ritual A", "Ritual B", "Ritual C", "Existencial", "Clinica"], start=1):
                conn.execute(
                    """
                    INSERT INTO tracks (id, file_path, file_name, title, artist, album, genre, status, updated_at)
                    VALUES (?, ?, ?, ?, 'Band', 'Alb', 'Metal', 'COMPLETED', ?);
                    """,
                    (i, f"/tmp/r_{i}.mp3", f"r_{i}.mp3", title, now_iso),
                )
                conn.execute(
                    """
                    INSERT INTO track_lyrics (track_id, lyrics_status, source, language, plain_lyrics)
                    VALUES (?, 'found', 'lrclib', 'es', ?);
                    """,
                    (i, f"Letra de prueba {i} con contenido suficiente para el análisis."),
                )
            conn.commit()

        emb = compute_lyric_embedding("ritual oscuro")
        save_track_lyrics_llm_atomic(
            track_id=1, llm_model="qwen", macro_theme_id=18,
            sub_topics=["rituales de sacrificio"], summary="Ritual oscuro.",
            emotional_tone="Oscuro", lyric_valence=-0.6, poetic_density=0.7,
            key_quote="Sacrifice", embedding=emb, db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=2, llm_model="qwen", macro_theme_id=18,
            sub_topics=["sacrificio ritual"], summary="Sacrificio en altar.",
            emotional_tone="Oscuro", lyric_valence=-0.6, poetic_density=0.7,
            key_quote="Altar", embedding=emb, db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=3, llm_model="qwen", macro_theme_id=18,
            sub_topics=["rituales sangrientos"], summary="Sangre ritual.",
            emotional_tone="Oscuro", lyric_valence=-0.6, poetic_density=0.7,
            key_quote="Blood", embedding=emb, db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=4, llm_model="qwen", macro_theme_id=9,
            sub_topics=["vacío existencial", "alienación tecnológica"],
            summary="Reflexión sobre la futilidad moderna y el absurdo.",
            emotional_tone="Desolador", lyric_valence=-0.5, poetic_density=0.8,
            key_quote="Nothing matters", embedding=emb, db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=5, llm_model="qwen", macro_theme_id=9,
            sub_topics=["vacío existencial", "ansiedad crónica"],
            summary="Ataques de pánico y depresión.",
            emotional_tone="Angustiado", lyric_valence=-0.7, poetic_density=0.6,
            key_quote="Can't breathe", embedding=emb, db_path=db_path,
        )

        res_rebal = rebalance_overloaded_macro_themes(db_path=db_path)
        assert res_rebal["tracks_moved_to_13"] == 1
        det4 = fetch_track_lyrics_detail(4, db_path=db_path)
        det5 = fetch_track_lyrics_detail(5, db_path=db_path)
        assert det4 is not None and det4["macro_theme_id"] == 13
        assert det5 is not None and det5["macro_theme_id"] == 9

        rebuild_topic_clusters(db_path=db_path)
        topics_18 = fetch_lyric_topics(macro_theme_id=18, limit=20, db_path=db_path)
        # "rituales de sacrificio" y "sacrificio ritual" deben haberse fusionado en un solo clúster de >=2 pistas
        assert any(t["track_count"] >= 2 for t in topics_18)
        assert all(t["name"][0].isupper() for t in topics_18)


def test_multivector_stanza_maxsim_rag() -> None:
    """Valida Opción A: segmentación de letra completa, persistencia float16 y recuperación MaxSim de estrofa final."""
    winter_block_1 = (
        "[Verse 1]\n"
        "Cae la nieve silenciosa sobre los pinos del valle blanco.\n"
        "El viento frío recorre las montañas dormidas bajo la niebla.\n"
        "Camino lento entre senderos helados mirando las nubes grises.\n"
        "Todo permanece inmóvil en la calma serena del invierno lejano.\n"
    )
    winter_block_2 = (
        "[Verse 2]\n"
        "Las ramas cubiertas de escarcha brillan bajo la pálida luna.\n"
        "Un arroyo congelado refleja el cielo tranquilo de enero.\n"
        "Respiro el aire puro de la sierra mientras cae la tarde.\n"
        "La cabaña de madera espera silenciosa al final del bosque.\n"
    )
    winter_block_3 = (
        "[Verse 3]\n"
        "Las huellas en la nieve desaparecen con la brisa nocturna.\n"
        "Las estrellas asoman tímidas detrás de las cumbres nevadas.\n"
        "El fuego de la chimenea ilumina las sombras suaves del salón.\n"
        "Descansa la tierra entera bajo un manto blanco infinito.\n"
    )
    winter_block_4 = (
        "[Verse 4]\n"
        "Crujen las ramas viejas del sendero helado bajo el silencio azul.\n"
        "La escarcha cubre los cristales de la ventana mientras oscurece.\n"
        "Un búho observa quieto desde lo alto del pino nevado.\n"
        "El aliento dibuja nubes blancas en la quietud de la noche.\n"
    )
    winter_block_5 = (
        "[Chorus]\n"
        "Bajo la nieve duerme el valle tranquilo de enero.\n"
        "No hay ruido en las montañas ni prisa en los senderos.\n"
        "La brisa helada mece los pinos bajo el cielo pálido.\n"
        "Todo descansa en la inmensa paz del bosque invernal.\n"
    )
    final_stanza = (
        "[Bridge]\n"
        "Cuando el reloj de arena se rompió frente al faro sumergido,\n"
        "las olas profundas guardaron aquel juramento bajo el océano.\n"
    )
    long_lyrics = "\n".join([winter_block_1, winter_block_2, winter_block_3, winter_block_4, winter_block_5, final_stanza])
    assert len(long_lyrics) > 1200

    chunks = neural_rag.split_lyrics_into_stanza_chunks(long_lyrics)
    assert len(chunks) >= 3, chunks
    assert any("reloj de arena" in ch.lower() and "faro sumergido" in ch.lower() for ch in chunks), chunks

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_multivector_maxsim.db"
        init_db(db_path)
        now_iso = "2026-11-21T16:00:00Z"

        tracks_data = [
            (1, "Banda Austral", "El Faro Final", "Paisaje Invernal", "Post-Rock", long_lyrics, "Descripción serena de montañas nevadas y calma invernal.", "Nieve blanca", 11, ["Invierno", "Montañas"]),
            (2, "Grupo Urbano", "Invierno Gris", "Ciudad Fría", "Indie", "Nieve y frío en la avenida de cemento gris.\nLuces de neón bajo la lluvia de enero.", "Escena urbana fría de invierno.", "Avenida gris", 5, ["Ciudad", "Frío"]),
            (3, "Pop Solar", "Verano Dorado", "Playa", "Pop", "Bailando todo el día en la arena caliente bajo el sol.\nMúsica y fiesta hasta el amanecer.", "Fiesta alegre de verano en la playa.", "Arena caliente", 4, ["Fiesta", "Verano"]),
        ]
        with get_db_connection(db_path) as conn:
            for tid, art, tit, alb, gen, *_rest in tracks_data:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 't.flac', 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, ?, 2024,
                        0, 'A minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        '{"bpm": 110.0, "rms_energy_mean": 0.15, "tonal_mode": 0}', '{}', '{}',
                        ?, ?
                    );
                    """,
                    (tid, f"E:/Test/mv_{tid}.flac", f"hmv_{tid}", tit, art, alb, gen, now_iso, now_iso),
                )
            conn.commit()

        for tid, art, tit, _alb, gen, lyr, summ, quote, mid, subs in tracks_data:
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="lrclib",
                language="es",
                is_synced=0,
                plain_lyrics=lyr,
                db_path=db_path,
            )
            emb = compute_lyric_embedding(
                summary=summ,
                themes=[llm_svc.MACRO_THEME_BY_ID[mid]["name"]],
                mood="Contemplativo",
                plain_lyrics=lyr,
                subthemes=subs,
                artist=art,
                title=tit,
                genre=gen,
            )
            save_track_lyrics_llm_atomic(
                track_id=tid,
                llm_model="test-model",
                macro_theme_id=mid,
                sub_topics=subs,
                summary=summ,
                emotional_tone="Contemplativo",
                lyric_valence=-0.1,
                poetic_density=0.75,
                key_quote=quote,
                embedding=emb,
                db_path=db_path,
            )

        llm_svc._RAG_BUNDLE_CACHE.clear()
        b1 = _get_rag_bundle(db_path=db_path)
        assert b1["chunk_emb_matrix"].ndim == 2 and b1["chunk_emb_matrix"].shape[1] == 768
        assert b1["track_chunk_ranges"].shape == (3, 2)
        assert b1["chunk_emb_matrix"].shape[0] >= 5

        with get_db_connection(db_path) as conn:
            row = conn.execute(
                "SELECT lyric_chunks_json, lyric_chunks_embedding_blob FROM track_lyrics WHERE track_id = 1;"
            ).fetchone()
        assert row is not None
        saved_chunks = json.loads(row["lyric_chunks_json"])
        assert len(saved_chunks) >= 3
        assert len(row["lyric_chunks_embedding_blob"]) == len(saved_chunks) * 768 * 2

        # Recarga desde SQLite (blobs float16 ya persistidos) sin recomputar en GPU
        llm_svc._RAG_BUNDLE_CACHE.clear()
        b2 = _get_rag_bundle(db_path=db_path)
        assert b2["chunk_emb_matrix"].shape == b1["chunk_emb_matrix"].shape
        assert b2["chunk_texts"] == b1["chunk_texts"]

        tb = LibraryAgentToolbox(b2, db_path=db_path)
        res = tb.tool_search_tracks_hybrid({
            "lyric_query": "reloj de arena roto junto a un faro bajo el mar",
            "limit": 3,
        })
        assert res["tracks"], res
        assert res["tracks"][0]["track_id"] == 1, res["tracks"]
        assert "reloj de arena" in res["tracks"][0]["lyric_snippet"].lower(), res["tracks"][0]
        assert "E5-MaxSim+FTS5" in res["modes_used"]


def test_followup_anti_repetition_and_entity_saturation() -> None:
    """Valida deduplicación por similitud, saturación de entidades/acrónimos y diversidad de follow-ups."""
    # 1. Rechazo de duplicados exactos y paráfrasis cercanas
    q_base = "¿Qué conexiones líricas comparten Jane's Addiction y Alice In Chains?"
    q_para = "¿Qué temas líricos comparten Alice In Chains y Jane's Addiction?"
    q_fresh = "¿Qué canciones de esta etapa tienen ritmo rápido (>120 BPM)?"
    assert llm_svc._are_followups_too_similar(q_base, q_base)
    assert llm_svc._are_followups_too_similar(q_base, q_para)
    assert not llm_svc._are_followups_too_similar(q_base, q_fresh)

    # 2. Detección de saturación por entidad y acrónimo (AIC, JA) tras 2 turnos
    prev_qs_2turns = [
        "¿Cómo cambian las temáticas de tu colección entre los años 1980s y los 1990s?",
        "¿Qué conexiones líricas comparten Jane's Addiction y Alice In Chains?",
        "Compara el uso del trauma psicológico entre Alice In Chains y Jane's Addiction.",
    ]
    sat_artists, sat_pairs, art_pats = llm_svc._detect_saturated_artists(
        previous_questions=prev_qs_2turns,
        current_query="¿Qué temas líricos comparten AIC y JA sobre el nihilismo?",
        candidate_artists=["Alice In Chains", "Jane's Addiction", "Soundgarden", "Stone Temple Pilots"],
    )
    assert "alice in chains" in sat_artists, sat_artists
    assert "jane's addiction" in sat_artists, sat_artists
    assert ("alice in chains", "jane's addiction") in sat_pairs, sat_pairs
    assert llm_svc._extract_mentioned_artists(
        "¿Qué otras temáticas oscuras comparten AIC y JA?", art_pats
    ) == {"alice in chains", "jane's addiction"}

    # Filtro rechaza preguntas con la pareja saturada (por nombre completo o siglas)
    filtered = llm_svc._filter_followup_candidates(
        candidates=[
            "¿Qué otras temáticas oscuras comparten AIC y JA?",
            "Compara el dolor existencial entre Alice In Chains y Jane's Addiction.",
            "¿Qué enfoque lírico aporta Soundgarden frente a estas canciones?",
            "¿Hay canciones con esta misma temática pero con ritmo rápido (>120 BPM)?",
        ],
        prior_texts=prev_qs_2turns,
        artist_patterns=art_pats,
        saturated_artists=sat_artists,
        saturated_pairs=sat_pairs,
        limit=2,
        max_saturated_mentions=0,
    )
    assert len(filtered) == 2, filtered
    assert all("Soundgarden" in q or "120 BPM" in q for q in filtered), filtered

    # 3. Flujo completo de generate_lyrics_followup_questions + endpoint FastAPI con LLM mockeado
    corpus = [
        {
            "id": 1,
            "artist": "Alice In Chains",
            "album": "Dirt",
            "title": "Down in a Hole",
            "year": 1992,
            "bpm": 86.0,
            "macro_theme_id": 2,
            "macro_theme_name": "Desamor y Duelo",
            "sub_topics": ["trauma psicológico", "nihilismo"],
        },
        {
            "id": 2,
            "artist": "Jane's Addiction",
            "album": "Ritual de lo Habitual",
            "title": "Three Days",
            "year": 1990,
            "bpm": 108.0,
            "macro_theme_id": 2,
            "macro_theme_name": "Desamor y Duelo",
            "sub_topics": ["exceso", "trauma psicológico"],
        },
        {
            "id": 3,
            "artist": "Soundgarden",
            "album": "Superunknown",
            "title": "Fell On Black Days",
            "year": 1994,
            "bpm": 106.0,
            "macro_theme_id": 2,
            "macro_theme_name": "Desamor y Duelo",
            "sub_topics": ["melancolía", "nihilismo"],
        },
        {
            "id": 4,
            "artist": "Karnivool",
            "album": "Sound Awake",
            "title": "New Day",
            "year": 2009,
            "bpm": 124.0,
            "macro_theme_id": 7,
            "macro_theme_name": "Introspección y Existencia",
            "sub_topics": ["búsqueda interior"],
        },
    ]
    fake_bundle = {
        "corpus": corpus,
        "artist_catalog": llm_svc._build_field_catalog(
            corpus,
            field="artist",
            norm_field="_artist_norm",
            merge_leading_article=True,
        ),
    }

    orig_get_bundle = llm_svc._get_rag_bundle
    orig_resolve = llm_svc._resolve_backend_and_model_with_url
    orig_ollama_chat = llm_svc._call_ollama_chat
    captured_prompts: list[str] = []
    try:
        llm_svc._get_rag_bundle = lambda db_path=None: fake_bundle
        llm_svc._resolve_backend_and_model_with_url = lambda *a, **kw: ("ollama", "qwen/qwen3.5-9b", "http://127.0.0.1:1234/v1")

        def _mock_followup_chat(messages, *args, **kwargs):
            captured_prompts.append(messages[1]["content"])
            return json.dumps({
                "questions": [
                    "¿Qué otras temáticas oscuras comparten AIC y JA?",
                    "¿Qué temas líricos comparten Alice In Chains y Jane's Addiction?",
                    "¿Cómo evoluciona el sonido de Karnivool hacia Introspección y Existencia?",
                    "¿Qué pistas del mismo tema superan los 120 BPM?",
                ]
            })

        llm_svc._call_ollama_chat = _mock_followup_chat

        res = llm_svc.generate_lyrics_followup_questions(
            query="Compara el uso del trauma psicológico entre Alice In Chains y Jane's Addiction.",
            answer="Ambas bandas exploran la vulnerabilidad y el conflicto interno...",
            matched_tracks=corpus[:2],
            previous_questions=[
                "¿Cómo cambian las temáticas de tu colección entre los años 1980s y los 1990s?",
                "¿Qué conexiones líricas comparten Jane's Addiction y Alice In Chains?",
                "Compara el uso del trauma psicológico entre Alice In Chains y Jane's Addiction.",
            ],
            previous_suggestions=[
                "¿Qué conexiones líricas comparten Jane's Addiction y Alice In Chains?",
            ],
        )
        qs = res["questions"]
        assert len(qs) == 2, qs
        assert all(
            not llm_svc._extract_mentioned_artists(q, art_pats) & {"alice in chains", "jane's addiction"}
            for q in qs
        ), qs
        assert any("Karnivool" in q for q in qs) and any("120 BPM" in q for q in qs), qs
        assert captured_prompts and "ENTIDADES SATURADAS" in captured_prompts[-1], captured_prompts

        # Verificar también el endpoint FastAPI con previous_questions y previous_suggestions
        client = TestClient(backend_main.app)
        api_resp = client.post(
            "/api/lyrics/chat/followups",
            json={
                "query": "Compara el uso del trauma psicológico entre Alice In Chains y Jane's Addiction.",
                "answer": "Respuesta de prueba",
                "matched_tracks": [],
                "previous_questions": prev_qs_2turns,
                "previous_suggestions": ["¿Qué conexiones líricas comparten Jane's Addiction y Alice In Chains?"],
            },
        )
        assert api_resp.status_code == 200, api_resp.text
        api_qs = api_resp.json()["questions"]
        assert len(api_qs) == 2, api_qs
        assert all(
            not llm_svc._extract_mentioned_artists(q, art_pats) & {"alice in chains", "jane's addiction"}
            for q in api_qs
        ), api_qs
    finally:
        llm_svc._get_rag_bundle = orig_get_bundle
        llm_svc._resolve_backend_and_model_with_url = orig_resolve
        llm_svc._call_ollama_chat = orig_ollama_chat


def test_file_added_at_sync_agent_and_suggestions() -> None:
    """Valida file_added_at (st_mtime): sync en disco, filtros/orden del agente y sugerencias dinámicas cruzadas."""
    import os
    from datetime import datetime, timezone
    from database import (
        get_lastfm_overlay_signature,
        register_scanned_files,
        sync_file_added_dates_from_disk,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        music_dir = tmp / "music"
        music_dir.mkdir(parents=True, exist_ok=True)
        db_path = tmp / "test_file_added.db"
        init_db(db_path)

        f_old = music_dir / "old_classic.flac"
        f_mid = music_dir / "mid_track.flac"
        f_new = music_dir / "new_drop.flac"
        for fp in (f_old, f_mid, f_new):
            fp.write_bytes(b"audio-stub")

        ts_old = datetime(2022, 4, 15, 10, 0, 0, tzinfo=timezone.utc).timestamp()
        ts_mid = datetime(2024, 6, 10, 12, 0, 0, tzinfo=timezone.utc).timestamp()
        ts_new = datetime(2026, 11, 10, 18, 30, 0, tzinfo=timezone.utc).timestamp()
        os.utime(f_old, (ts_old, ts_old))
        os.utime(f_mid, (ts_mid, ts_mid))
        os.utime(f_new, (ts_new, ts_new))

        # 1. Registro inicial + sync_file_added_dates_from_disk
        register_scanned_files([f_old, f_mid, f_new], str(music_dir), db_path=db_path)
        with get_db_connection(db_path) as conn:
            conn.execute("UPDATE tracks SET status = 'COMPLETED', file_added_at = NULL;")
            conn.commit()

        sig_before = get_lastfm_overlay_signature(db_path)
        sync_res = sync_file_added_dates_from_disk(db_path=db_path)
        assert sync_res["updated"] == 3, sync_res
        assert sync_res["missing"] == 0, sync_res
        assert sync_res["min_date"].startswith("2022-04-15")
        assert sync_res["max_date"].startswith("2026-11-10")
        sig_after = get_lastfm_overlay_signature(db_path)
        assert sig_after != sig_before

        # 2. Ordenación y filtrado min/max por file_added en search_lyrics_database_tracks
        res_desc = search_lyrics_database_tracks(sort_by="file_added", sort_dir="desc", db_path=db_path)
        assert len(res_desc["items"]) == 3
        assert res_desc["items"][0]["file_added_at"].startswith("2026-11-10")
        assert res_desc["items"][-1]["file_added_at"].startswith("2022-04-15")

        res_range = search_lyrics_database_tracks(
            min_added_date="2024-01-01",
            max_added_date="2024-12-31",
            sort_by="file_added",
            db_path=db_path,
        )
        assert res_range["total"] == 1
        assert res_range["items"][0]["file_added_at"].startswith("2024-06-10")

        res_exact_day = search_lyrics_database_tracks(
            min_added_date="2026-11-10",
            max_added_date="2026-11-10",
            db_path=db_path,
        )
        assert res_exact_day["total"] == 1
        assert res_exact_day["items"][0]["file_added_at"].startswith("2026-11-10")

        res_min_only = search_lyrics_database_tracks(min_added_date="2024-06-10", db_path=db_path)
        assert res_min_only["total"] == 2

        res_max_only = search_lyrics_database_tracks(max_added_date="2024-06-10", db_path=db_path)
        assert res_max_only["total"] == 2

    # 3. Agente chatbot (filtros added_date_range, sort_by recently_added/earliest_added, stats)
    #    y sugerencias dinámicas cruzadas con file_added_at
    rng = np.random.default_rng(123)
    corpus = []
    emb_rows = []
    specs = [
        # (art, alb, rel_yr, gen, added_iso, bpm, dr, mode, val, poet, rating, plays, macro_id)
        ("Vela Roja", "Ecos Nuevos", 2025, "Indie Rock", "2026-11-05T10:00:00+00:00", 132.0, 15.5, 0, -0.55, 0.78, 5.0, 8, 2),
        ("Vela Roja", "Ecos Nuevos", 2025, "Indie Rock", "2026-11-04T10:00:00+00:00", 128.0, 16.0, 0, -0.50, 0.74, 4.5, 0, 2),
        ("Vela Roja", "Ecos Nuevos", 2025, "Indie Rock", "2026-11-03T10:00:00+00:00", 126.0, 15.2, 0, -0.45, 0.71, 0.0, 0, 2),
        ("Vela Roja", "Ecos Nuevos", 2025, "Indie Rock", "2026-10-29T10:00:00+00:00", 118.0, 14.5, 1, 0.40, 0.70, 4.5, 5, 1),
        ("Retro Pulse", "Tape 1984", 1984, "Synthpop", "2026-10-20T10:00:00+00:00", 124.0, 15.0, 0, -0.48, 0.69, 4.0, 0, 2),
        ("Classic Dust", "Vinyl 1979", 1979, "Post-Punk", "2026-10-18T10:00:00+00:00", 138.0, 16.2, 0, -0.52, 0.76, 0.0, 0, 3),
        ("Old Echo", "Archive 1991", 1991, "Shoegaze", "2026-10-15T10:00:00+00:00", 122.0, 14.8, 0, -0.42, 0.72, 4.5, 6, 2),
        ("Veteran Sun", "First Light", 2012, "Post-Rock", "2023-03-10T10:00:00+00:00", 92.0, 14.0, 1, 0.45, 0.80, 5.0, 25, 1),
        ("Veteran Sun", "First Light", 2012, "Post-Rock", "2023-03-11T10:00:00+00:00", 88.0, 13.5, 1, 0.42, 0.75, 4.5, 18, 1),
        ("Veteran Sun", "First Light", 2012, "Post-Rock", "2023-03-12T10:00:00+00:00", 96.0, 12.0, 0, -0.30, 0.73, 0.0, 0, 2),
        ("Iron Loom", "Deep Vault", 2010, "Metal", "2023-05-01T10:00:00+00:00", 145.0, 9.0, 0, -0.60, 0.71, 4.5, 14, 3),
        ("Iron Loom", "Deep Vault", 2010, "Metal", "2023-05-02T10:00:00+00:00", 140.0, 8.5, 0, -0.58, 0.68, 0.0, 0, 3),
        ("Nordic Mist", "Fjord", 2015, "Indie Rock", "2023-07-20T10:00:00+00:00", 104.0, 11.0, 0, -0.35, 0.74, 0.0, 0, 2),
        ("Glass Harbour", "Tides", 2018, "Indie Rock", "2023-08-14T10:00:00+00:00", 110.0, 12.5, 1, 0.35, 0.77, 0.0, 0, 1),
    ]
    for idx, (art, alb, yr, gen, add_iso, bpm, dr, mode, val, poet, rat, plays, mid) in enumerate(specs, start=1):
        vec = rng.normal(size=(768,)).astype(np.float32)
        vec /= np.linalg.norm(vec)
        emb_rows.append(vec)
        corpus.append({
            "id": idx,
            "title": f"Song {idx} Horizon",
            "artist": art,
            "album": alb,
            "year": yr,
            "genre": gen,
            "file_added_at": add_iso,
            "language": "es",
            "lyrics_status": "found",
            "llm_status": "analyzed",
            "tonal_mode": mode,
            "camelot_code": "8A" if mode == 0 else "8B",
            "duration_sec": 220.0,
            "spectral_centroid_mean": 2100.0,
            "bpm": bpm,
            "rms_energy_mean": 0.22,
            "dynamic_range_db": dr,
            "lyric_valence": val,
            "poetic_density": poet,
            "user_rating": rat,
            "user_play_count": plays,
            "emotional_tone": "Melancólico" if val < 0 else "Luminoso",
            "sub_topics": ["memoria", "viaje"],
            "macro_theme_id": mid,
            "macro_theme_name": llm_svc.MACRO_THEME_BY_ID[mid]["name"],
            "key_quote": f"Verso real de prueba número {idx}",
            "embedding": vec,
        })

    bundle = {
        "corpus": corpus,
        "emb_matrix": np.vstack(emb_rows),
        "artist_catalog": llm_svc._build_field_catalog(corpus, field="artist", norm_field="_artist_norm", merge_leading_article=True),
        "album_catalog": llm_svc._build_field_catalog(corpus, field="album", norm_field="_album_norm"),
        "track_catalog": llm_svc._build_field_catalog(corpus, field="title", norm_field="_title_norm"),
        "genre_catalog": llm_svc._build_genre_catalog(corpus),
    }

    tb = LibraryAgentToolbox(bundle)
    res_recent = tb.tool_search_tracks_hybrid({
        "added_date_range": ["2026-10", "2026-12"],
        "sort_by": "recently_added",
        "limit": 10,
    })
    assert res_recent["total_matching_filters"] == 7
    assert res_recent["tracks"][0]["track_id"] == 1
    assert res_recent["tracks"][0]["file_added_at"] == "2026-11-05"

    res_oldest = tb.tool_search_tracks_hybrid({
        "added_date_range": [None, "2023"],
        "only_unplayed": True,
        "sort_by": "earliest_added",
        "limit": 10,
    })
    assert res_oldest["total_matching_filters"] == 4
    assert res_oldest["tracks"][0]["file_added_at"] == "2023-03-12"

    prof_glob = tb.tool_get_entity_profile_and_stats({"entity_type": "global"})
    assert prof_glob["added_date_range"] == ["2023-03-10", "2026-11-05"]
    assert {x["year"]: x["count"] for x in prof_glob["added_by_year"]} == {2026: 7, 2023: 7}

    prof_art = tb.tool_get_entity_profile_and_stats({"entity_type": "artist", "entity_name": "Vela Roja"})
    assert prof_art["added_date_range"] == ["2026-10-29", "2026-11-05"]
    assert prof_art["discography_by_album"][0]["added_date_range"] == ["2026-10-29", "2026-11-05"]

    fams = llm_svc._build_initial_suggestion_families(
        bundle=bundle,
        corpus=corpus,
        emb_matrix=bundle["emb_matrix"],
        active_items=corpus,
        macro_theme_id=None,
    )
    fam_ids = {fid for _grp, fid, _kind, _cands in fams}
    expected_new_fams = {
        "recent_added_artist_spotlight",
        "recent_added_album_spotlight",
        "recent_added_unplayed_gems",
        "recent_added_instant_hits",
        "retro_acquisitions_contrast",
        "acquisition_taste_evolution",
        "forgotten_veterans_rescue",
        "acquisition_year_genre_or_theme_wave",
        "recent_added_acoustic_mood_profile",
        "veteran_pillars_scrobble_plex",
    }
    missing_fams = expected_new_fams - fam_ids
    assert not missing_fams, f"Faltan familias dinámicas de file_added_at: {missing_fams}"


def test_qwen35_tool_call_xml_and_last_turn_guard() -> None:
    """Verifica el parser XML de Qwen 3.5, el filtrado de <tool_call> y el cierre seguro en el último turno."""
    qwen_xml_call = (
        "<tool_call>\n"
        "<function=search_tracks_hybrid>\n"
        "<parameter=lyric_query>\n"
        "canciones suaves sobre amor y romance, sentimientos tiernos\n"
        "</parameter>\n"
        "<parameter=macro_themes>\n"
        '["1"]\n'
        "</parameter>\n"
        "<parameter=energy_range>\n"
        "[0, 0.5]\n"
        "</parameter>\n"
        "<parameter=limit>\n"
        "30\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )

    # 1. Limpieza de bloques <think> y <tool_call> (JSON, XML y sin cerrar)
    dirty_text = (
        "<think>razonamiento interno</think>\n"
        "Selección inicial.\n"
        f"{qwen_xml_call}\n"
        '<tool_call>{"name": "get_entity_profile_and_stats", "arguments": {"entity_type": "global"}}</tool_call>\n'
        "<tool_call><function=unfinished_call"
    )
    assert agent_svc._strip_non_answer_blocks(dirty_text) == "Selección inicial."
    assert agent_svc._strip_non_answer_blocks(qwen_xml_call) == ""

    # 2. Parseo inline tanto de JSON como de formato XML Qwen 3.5
    json_inline = '<tool_call>{"name": "get_entity_profile_and_stats", "arguments": {"entity_type": "global"}}</tool_call>'
    parsed_json_calls = agent_svc._extract_inline_tool_calls_from_text(json_inline)
    assert len(parsed_json_calls) == 1
    assert parsed_json_calls[0]["function"]["name"] == "get_entity_profile_and_stats"
    assert json.loads(parsed_json_calls[0]["function"]["arguments"]) == {"entity_type": "global"}

    parsed_xml_calls = agent_svc._extract_inline_tool_calls_from_text(qwen_xml_call)
    assert len(parsed_xml_calls) == 1
    assert parsed_xml_calls[0]["function"]["name"] == "search_tracks_hybrid"
    parsed_xml_args = json.loads(parsed_xml_calls[0]["function"]["arguments"])
    assert parsed_xml_args == {
        "lyric_query": "canciones suaves sobre amor y romance, sentimientos tiernos",
        "macro_themes": ["1"],
        "energy_range": [0, 0.5],
        "limit": 30,
    }

    # 2B. Verificación directa del streaming SSE con chunks XML de Qwen 3.5
    class _FakeSSEResp:
        def __init__(self, lines: list[str]) -> None:
            self._lines = lines

        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

    class _FakeStreamCtx:
        def __init__(self, lines: list[str]) -> None:
            self._resp = _FakeSSEResp(lines)

        async def __aenter__(self):
            return self._resp

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _FakeAsyncClient:
        def __init__(self, chunks: list[str]) -> None:
            self._lines = [
                f"data: {json.dumps({'choices': [{'delta': {'content': ch}, 'finish_reason': None}]})}"
                for ch in chunks
            ] + [
                f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}]})}",
                "data: [DONE]",
            ]

        def stream(self, method: str, url: str, json: dict):  # noqa: A002
            return _FakeStreamCtx(self._lines)

    async def _run_stream_turn_check(tools_arg):
        chunks = [qwen_xml_call[i : i + 18] for i in range(0, len(qwen_xml_call), 18)]
        events = []
        async for ev in agent_svc._stream_llm_turn_with_tools(
            messages=[{"role": "user", "content": "hola"}],
            base_url="http://127.0.0.1:1234/v1",
            model_name="qwen/qwen3.5-9b",
            tools=tools_arg,
            max_tokens=512,
            num_ctx=8192,
            async_client=_FakeAsyncClient(chunks),
        ):
            events.append(ev)
        return events

    evs_with_tools = asyncio.run(_run_stream_turn_check(agent_svc.AGENT_TOOLS_SCHEMA))
    assert not [e for e in evs_with_tools if e["kind"] == "delta"]
    end_with_tools = next(e for e in evs_with_tools if e["kind"] == "turn_end")
    assert end_with_tools["content"] == ""
    assert len(end_with_tools["tool_calls"]) == 1
    assert end_with_tools["tool_calls"][0]["function"]["name"] == "search_tracks_hybrid"

    evs_no_tools = asyncio.run(_run_stream_turn_check(None))
    assert not [e for e in evs_no_tools if e["kind"] == "delta"]
    end_no_tools = next(e for e in evs_no_tools if e["kind"] == "turn_end")
    assert end_no_tools["content"] == ""

    # 3. Bundle mínimo en memoria para probar agotamiento de 4 iteraciones + último turno + reintento
    rng = np.random.default_rng(7)
    vec = rng.normal(size=(768,)).astype(np.float32)
    vec /= np.linalg.norm(vec)
    corpus = [{
        "id": 101,
        "title": "Susurro Nocturno",
        "artist": "Vela Roja",
        "album": "Ecos Suaves",
        "year": 2024,
        "genre": "Indie Folk",
        "file_added_at": "2026-10-10T10:00:00+00:00",
        "language": "es",
        "lyrics_status": "found",
        "llm_status": "analyzed",
        "tonal_mode": 1,
        "camelot_code": "8B",
        "duration_sec": 210.0,
        "spectral_centroid_mean": 1400.0,
        "bpm": 84.0,
        "rms_energy_mean": 0.14,
        "dynamic_range_db": 11.0,
        "lyric_valence": 0.45,
        "poetic_density": 0.72,
        "user_rating": 4.5,
        "user_play_count": 3,
        "emotional_tone": "Tierno",
        "sub_topics": ["amor", "romance"],
        "macro_theme_id": 1,
        "macro_theme_name": agent_svc.MACRO_THEME_BY_ID[1]["name"],
        "key_quote": "Amor suave bajo la lluvia.",
        "embedding": vec,
    }]
    bundle = {
        "corpus": corpus,
        "emb_matrix": np.vstack([vec]),
        "artist_catalog": llm_svc._build_field_catalog(corpus, field="artist", norm_field="_artist_norm", merge_leading_article=True),
        "album_catalog": llm_svc._build_field_catalog(corpus, field="album", norm_field="_album_norm"),
        "track_catalog": llm_svc._build_field_catalog(corpus, field="title", norm_field="_title_norm"),
        "genre_catalog": llm_svc._build_genre_catalog(corpus),
    }

    # 3A. Flujo síncrono: 4 tool calls -> 5º turno con _system_note devuelve vacío -> 1 reintento limpio
    sync_calls: list[dict] = []
    orig_sync_call = agent_svc._call_llm_with_tools_sync

    def _mock_sync_exhausted(messages, base_url, model_name, tools, max_tokens, num_ctx, client):
        call_num = len(sync_calls)
        sync_calls.append({"messages": list(messages), "tools": tools})
        if call_num < 4:
            return (
                "",
                [{
                    "id": f"tc_{call_num}",
                    "type": "function",
                    "function": {"name": "search_tracks_hybrid", "arguments": json.dumps({"macro_themes": ["1"], "limit": 5})},
                }],
                "tool_calls",
            )
        if call_num == 4:
            last_tool_msg = next(m for m in reversed(messages) if m.get("role") == "tool")
            tool_payload = json.loads(last_tool_msg["content"])
            assert "_system_note" in tool_payload
            assert tools is None
            # Simula que Qwen devolvió solo <tool_call>...</tool_call> y quedó "" tras limpiarlo
            return ("", [], "stop")
        assert messages[-1]["role"] == "user"
        assert "No puedes llamar más herramientas" in messages[-1]["content"]
        assert tools is None
        return ("### Selección Romántica\n- **Susurro Nocturno** — Vela Roja", [], "stop")

    try:
        agent_svc._call_llm_with_tools_sync = _mock_sync_exhausted
        res_sync = agent_svc.run_agentic_lyrics_chat(
            query="Canciones suaves sobre amor y romance",
            bundle=bundle,
            base_url="http://127.0.0.1:1234/v1",
            model_name="qwen/qwen3.5-9b",
        )
    finally:
        agent_svc._call_llm_with_tools_sync = orig_sync_call

    assert len(sync_calls) == 6
    assert "<tool_call>" not in res_sync["answer"]
    assert "Susurro Nocturno" in res_sync["answer"]
    assert res_sync["matched_track_ids"] == [101]

    # 3B. Flujo streaming SSE: 4 tool calls -> 5º turno con _system_note emite solo <tool_call> -> reintento limpio
    stream_calls: list[dict] = []
    orig_stream_turn = agent_svc._stream_llm_turn_with_tools

    async def _mock_stream_exhausted(messages, base_url, model_name, tools, max_tokens, num_ctx, async_client):
        call_num = len(stream_calls)
        stream_calls.append({"messages": list(messages), "tools": tools})
        if call_num < 4:
            yield {
                "kind": "turn_end",
                "content": "",
                "tool_calls": [{
                    "id": f"stc_{call_num}",
                    "type": "function",
                    "function": {"name": "search_tracks_hybrid", "arguments": json.dumps({"macro_themes": ["1"], "limit": 5})},
                }],
                "finish_reason": "tool_calls",
            }
            return
        if call_num == 4:
            last_tool_msg = next(m for m in reversed(messages) if m.get("role") == "tool")
            tool_payload = json.loads(last_tool_msg["content"])
            assert "_system_note" in tool_payload
            assert tools is None
            # Simula que el filtro live ocultó <tool_call>...</tool_call> dejando content="" y sin deltas
            yield {"kind": "turn_end", "content": "", "tool_calls": [], "finish_reason": "stop"}
            return
        assert messages[-1]["role"] == "user"
        assert "No puedes llamar más herramientas" in messages[-1]["content"]
        assert tools is None
        yield {"kind": "delta", "content": "### Selección Romántica\n- **Susurro Nocturno** — Vela Roja"}
        yield {
            "kind": "turn_end",
            "content": "### Selección Romántica\n- **Susurro Nocturno** — Vela Roja",
            "tool_calls": [],
            "finish_reason": "stop",
        }

    async def _collect_exhausted_sse() -> list[tuple[str, dict]]:
        evs: list[tuple[str, dict]] = []
        async for raw in agent_svc.stream_agentic_lyrics_chat(
            query="Canciones suaves sobre amor y romance",
            bundle=bundle,
            base_url="http://127.0.0.1:1234/v1",
            model_name="qwen/qwen3.5-9b",
        ):
            ev_name = ""
            ev_data = {}
            for line in raw.strip().splitlines():
                if line.startswith("event:"):
                    ev_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    ev_data = json.loads(line.split(":", 1)[1].strip())
            if ev_name:
                evs.append((ev_name, ev_data))
        return evs

    try:
        agent_svc._stream_llm_turn_with_tools = _mock_stream_exhausted
        sse_events = asyncio.run(_collect_exhausted_sse())
    finally:
        agent_svc._stream_llm_turn_with_tools = orig_stream_turn

    assert len(stream_calls) == 6
    delta_text = "".join(d["content"] for name, d in sse_events if name == "delta")
    done_ev = next(d for name, d in sse_events if name == "done")
    assert "<tool_call>" not in delta_text
    assert "<tool_call>" not in done_ev["answer"]
    assert "Susurro Nocturno" in delta_text
    assert done_ev["matched_track_ids"] == [101]


def test_poetic_density_filter_and_agent_safeguards() -> None:
    """Verifica poetic_density_range, sample_note, overlap_note, caché anti-duplicados y prompt."""
    search_schema = next(
        t["function"] for t in agent_svc.AGENT_TOOLS_SCHEMA
        if t.get("function", {}).get("name") == "search_tracks_hybrid"
    )
    assert "poetic_density_range" in search_schema["parameters"]["properties"]

    rng = np.random.default_rng(19)
    specs = [
        (1, "The Powers That B", "Death Grips", 332.0, 0.72),
        (2, "Simulacra, Pt. I", "The Ocean", 577.0, 0.92),
        (3, "Apex Verse", "Poet A", 360.0, 0.98),
        (4, "Deep Stanza", "Poet B", 410.0, 0.96),
        (5, "Verbose Odyssey", "Poet C", 450.0, 0.95),
        (6, "Plain Long Track", "Prose Band", 400.0, 0.40),
        (7, "Short Poetic Track", "Mini Poet", 180.0, 0.99),
        (8, "Unscored Long Track", "No Score", 350.0, None),
    ]
    corpus = []
    emb_rows = []
    for tid, title, artist, dur, pd in specs:
        vec = rng.normal(size=(768,)).astype(np.float32)
        vec /= np.linalg.norm(vec)
        emb_rows.append(vec)
        corpus.append({
            "id": tid,
            "title": title,
            "artist": artist,
            "album": f"Album {tid}",
            "year": 2020,
            "genre": "Progressive Metal",
            "language": "en",
            "lyrics_status": "found",
            "llm_status": "analyzed",
            "duration_sec": dur,
            "bpm": 120.0,
            "rms_energy_mean": 0.25,
            "dynamic_range_db": 10.0,
            "poetic_density": pd,
            "macro_theme_id": 1,
            "macro_theme_name": agent_svc.MACRO_THEME_BY_ID[1]["name"],
            "sub_topics": ["cosmos"],
            "emotional_tone": "Intenso",
            "key_quote": f"Quote {tid}",
            "embedding": vec,
        })

    bundle = {
        "corpus": corpus,
        "emb_matrix": np.vstack(emb_rows),
        "artist_catalog": llm_svc._build_field_catalog(corpus, field="artist", norm_field="_artist_norm", merge_leading_article=True),
        "album_catalog": llm_svc._build_field_catalog(corpus, field="album", norm_field="_album_norm"),
        "track_catalog": llm_svc._build_field_catalog(corpus, field="title", norm_field="_title_norm"),
        "genre_catalog": llm_svc._build_genre_catalog(corpus),
    }

    tb = LibraryAgentToolbox(bundle)

    # 1. poetic_density_range + sample_note cuando total_matching_filters > len(tracks)
    res_top2 = tb.tool_search_tracks_hybrid({
        "duration_seconds_range": [300, 9999],
        "poetic_density_range": [0.65, 1.0],
        "sort_by": "most_poetic",
        "limit": 2,
    })
    assert res_top2["total_matching_filters"] == 5
    assert [t["track_id"] for t in res_top2["tracks"]] == [3, 4]
    assert tb.detected_filters.get("poetic_density_range") == [0.65, 1.0]
    assert "sample_note" in res_top2
    assert "NO significa que no exista" in res_top2["sample_note"]

    # 2. Omisión de sample_note cuando se devuelven todas las coincidencias + fallback min_poetic_density
    res_all = tb.tool_search_tracks_hybrid({
        "duration_seconds_range": [300, 9999],
        "min_poetic_density": 0.65,
        "sort_by": "most_poetic",
        "limit": 10,
    })
    assert res_all["total_matching_filters"] == 5
    assert len(res_all["tracks"]) == 5
    assert "sample_note" not in res_all
    assert tb.detected_filters.get("poetic_density_range") == [0.65, None]

    # Rango acotado excluye los >= 0.95 y permite encontrar exactamente track 1 (0.72) y track 2 (0.92)
    res_mid = tb.tool_search_tracks_hybrid({
        "duration_seconds_range": [300, 9999],
        "poetic_density_range": [0.65, 0.93],
        "sort_by": "most_poetic",
        "limit": 10,
    })
    assert {t["track_id"] for t in res_mid["tracks"]} == {1, 2}

    # 3. overlap_note cuando una búsqueda distinta devuelve >= 85% de los mismos IDs
    tb_ov = LibraryAgentToolbox(bundle)
    first_ov = tb_ov.tool_search_tracks_hybrid({
        "duration_seconds_range": [300, 9999],
        "poetic_density_range": [0.90, 1.0],
        "sort_by": "most_poetic",
        "limit": 4,
    })
    assert "overlap_note" not in first_ov
    second_ov = tb_ov.tool_search_tracks_hybrid({
        "duration_seconds_range": [300, 9999],
        "poetic_density_range": [0.65, 1.0],
        "sort_by": "most_poetic",
        "limit": 4,
    })
    assert "overlap_note" in second_ov
    assert "resolve_library_entities" in second_ov["overlap_note"]

    # 4. toolbox.execute suprime llamadas exactamente repetidas sin añadir otro paso a retrieval_steps
    tb_exec = LibraryAgentToolbox(bundle)
    exec_args = {"duration_seconds_range": [300, 9999], "poetic_density_range": [0.65, 1.0], "limit": 2}
    r1 = tb_exec.execute("search_tracks_hybrid", exec_args)
    assert "duplicate_call" not in r1
    steps_after_first = len(tb_exec.retrieval_steps)
    r2 = tb_exec.execute("search_tracks_hybrid", dict(exec_args))
    assert r2.get("duplicate_call") is True
    assert r2.get("total_matching_filters") == 5
    assert r2.get("returned_count") == 2
    assert len(tb_exec.retrieval_steps) == steps_after_first

    # 5. System prompt incluye instrucciones para verificar ejemplos y no negar existencia por corte Top-N
    sys_prompt = agent_svc._build_agent_system_prompt(bundle, 0)
    assert "resolve_library_entities" in sys_prompt
    assert "artists=[...]" in sys_prompt
    assert "no existe en la base de datos" in sys_prompt


def test_homonymous_artist_album_disambiguation() -> None:
    """Verifica desambiguación automática cuando un álbum comparte nombre con su artista."""
    rng = np.random.default_rng(42)
    specs = [
        (1, "Kronos", "Rings Of Saturn", "Rings of Saturn", 2007, True, "none", None),
        (2, "Shrine", "Rings Of Saturn", "Rings of Saturn", 2007, True, "none", None),
        (3, "Mind Palace", "Rings Of Saturn", "Rings of Saturn", 2007, True, "none", None),
        (4, "Peeling Arteries", "Rings Of Saturn", "Dingir", 2012, False, "analyzed", "ritual de sacrificio"),
        (5, "Shards of Scorched Flesh", "Rings Of Saturn", "Dingir", 2012, False, "analyzed", "Rituales de sacrificio"),
        (6, "Godless Times", "Rings Of Saturn", "Lugal Ki En", 2014, False, "analyzed", "exterminación ritual"),
        (7, "Beckon", "Rings Of Saturn", "Lugal Ki En", 2014, False, "analyzed", "invocación demoníaca"),
    ]
    corpus = []
    emb_rows = []
    for tid, title, artist, album, year, is_inst, llm_status, sub_topic in specs:
        vec = rng.normal(size=(768,)).astype(np.float32)
        vec /= np.linalg.norm(vec)
        emb_rows.append(vec)
        corpus.append({
            "id": tid,
            "title": title,
            "artist": artist,
            "album": album,
            "year": year,
            "genre": "Technical Deathcore",
            "language": "" if is_inst else "en",
            "is_instrumental": is_inst,
            "lyrics_status": "none" if is_inst else "found",
            "llm_status": llm_status,
            "duration_sec": 300.0,
            "bpm": 150.0,
            "rms_energy_mean": 0.30,
            "dynamic_range_db": 12.0,
            "poetic_density": None if is_inst else 0.78,
            "macro_theme_id": None if is_inst else 13,
            "macro_theme_name": "" if is_inst else agent_svc.MACRO_THEME_BY_ID[13]["name"],
            "sub_topics": [] if sub_topic is None else [sub_topic],
            "emotional_tone": "" if is_inst else "Oscuro",
            "key_quote": "" if is_inst else f"Ritual verse in {title}",
            "embedding": vec,
        })

    bundle = {
        "corpus": corpus,
        "emb_matrix": np.vstack(emb_rows),
        "artist_catalog": llm_svc._build_field_catalog(corpus, field="artist", norm_field="_artist_norm", merge_leading_article=True),
        "album_catalog": llm_svc._build_field_catalog(corpus, field="album", norm_field="_album_norm"),
        "track_catalog": llm_svc._build_field_catalog(corpus, field="title", norm_field="_title_norm"),
        "genre_catalog": llm_svc._build_genre_catalog(corpus),
    }

    tb = LibraryAgentToolbox(bundle)

    # 1. resolve_library_entities con ambos campos marca homonymous_artist y disambiguation_note
    res_both = tb.tool_resolve_library_entities({"artists": ["Rings Of Saturn"], "albums": ["Rings Of Saturn"]})
    assert len(res_both["albums"]) == 1
    assert res_both["albums"][0]["homonymous_artist"] == {"canonical": "Rings Of Saturn", "track_count": 7}
    assert "disambiguation_note" in res_both

    # 2. resolve_library_entities solo con albums añade al artista homónimo en artists y emite disambiguation_note
    res_alb_only = tb.tool_resolve_library_entities({"albums": ["Rings Of Saturn"]})
    assert any(a["canonical"] == "Rings Of Saturn" and a["track_count"] == 7 for a in res_alb_only["artists"])
    assert "disambiguation_note" in res_alb_only

    # 3. get_entity_profile_and_stats sobre el álbum homónimo devuelve homonymous_artist_warning con stats reales del artista
    prof_hom_alb = tb.tool_get_entity_profile_and_stats({"entity_type": "album", "entity_name": "Rings of Saturn"})
    assert prof_hom_alb["found"] is True
    assert prof_hom_alb["track_count"] == 3
    warn = prof_hom_alb.get("homonymous_artist_warning") or ""
    assert "7 pistas" in warn
    assert "3 álbumes" in warn
    assert "4 con letra analizada" in warn

    # 4. get_entity_profile_and_stats sobre álbum no homónimo no incluye homonymous_artist_warning
    prof_dingir = tb.tool_get_entity_profile_and_stats({"entity_type": "album", "entity_name": "Dingir"})
    assert prof_dingir["found"] is True
    assert "homonymous_artist_warning" not in prof_dingir

    # 5. System prompt incluye regla explícita de desambiguación de homónimos
    sys_prompt = agent_svc._build_agent_system_prompt(bundle, 0)
    assert "homónimo" in sys_prompt
    assert "homonymous_artist_warning" in sys_prompt


def test_chat_subtopic_scope_filtering() -> None:
    """Valida fetch_topic_scope_info, prioridad de topic_id sobre macro_theme_id en RAG y sugerencias iniciales."""
    from models import LyricsChatRequest

    req = LyricsChatRequest(query="test", macro_theme_id=None, topic_id=42)
    assert req.topic_id == 42

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_subtopic_scope.db"
        init_db(db_path)

        rows = [
            (1, "E:/Test/s1.flac", "Lluvia Nocturna", "Alpha Rain", "Rain Album", "Synthpop", 2021, "C minor", 1, "Lluvia Nocturna", "lluvia noche"),
            (2, "E:/Test/s2.flac", "Gotas de Cristal", "Alpha Rain", "Rain Album", "Synthpop", 2021, "C minor", 1, "Lluvia Nocturna", "gotas cristal"),
            (3, "E:/Test/s3.flac", "Charcos Grises", "Alpha Rain", "Rain Album", "Synthpop", 2022, "D minor", 1, "Lluvia Nocturna", "charcos grises"),
            (4, "E:/Test/s4.flac", "Tormenta Azul", "Alpha Rain", "Rain Album", "Synthpop", 2022, "E minor", 1, "Lluvia Nocturna", "tormenta azul"),
            (5, "E:/Test/s5.flac", "Fuego Urbano", "Beta Blaze", "Blaze LP", "Rock", 2020, "A minor", 1, "Fuego Rebelde", "fuego rebelde"),
            (6, "E:/Test/s6.flac", "Ceniza Viva", "Beta Blaze", "Blaze LP", "Rock", 2020, "A minor", 1, "Fuego Rebelde", "ceniza viva"),
            (7, "E:/Test/s7.flac", "Estrella Lejana", "Gamma Orbit", "Cosmos LP", "Ambient", 2023, "F major", 4, "Viaje Estelar", "estrella cosmos"),
        ]
        with get_db_connection(db_path) as conn:
            for tid, fpath, title, artist, album, genre, year, mkey, macro_id, sub_name, words in rows:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 's.flac', 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, ?, ?,
                        0, ?, 0,
                        'COMPLETED', 'NORMAL', 2,
                        '{"bpm": 120.0, "rms_energy_mean": 0.2, "duration_sec": 200.0, "tonal_mode": 0}',
                        '{}', '{}',
                        '2026-11-14T12:00:00Z', '2026-11-14T12:00:00Z'
                    );
                    """,
                    (tid, fpath, f"h_{tid}", title, artist, album, genre, year, mkey),
                )
            conn.commit()

        save_track_lyrics_batch(
            [
                {
                    "track_id": tid,
                    "lyrics_status": "found",
                    "plain_lyrics": f"Versos sobre {words} en la ciudad",
                    "language": "es",
                    "source": "local",
                }
                for tid, _, _, _, _, _, _, _, _, _, words in rows
            ],
            db_path=db_path,
        )
        save_track_lyrics_llm_batch(
            [
                {
                    "track_id": tid,
                    "llm_status": "analyzed",
                    "macro_theme_id": macro_id,
                    "sub_topics": [sub_name],
                    "summary": f"Tema sobre {sub_name}",
                    "emotional_tone": "melancólico",
                    "lyric_valence": -0.2,
                    "poetic_density": 0.6,
                    "key_quote": f"Versos sobre {words}",
                }
                for tid, _, _, _, _, _, _, _, macro_id, sub_name, words in rows
            ],
            db_path=db_path,
        )

        with get_db_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO lyric_topics (id, name, normalized_name, macro_theme_id, description, keywords_json, track_count)
                VALUES
                    (101, 'Lluvia Nocturna', 'lluvia nocturna', 1, 'Lluvia', '["lluvia"]', 4),
                    (102, 'Fuego Rebelde', 'fuego rebelde', 1, 'Fuego', '["fuego"]', 2),
                    (103, 'Viaje Estelar', 'viaje estelar', 4, 'Cosmos', '["cosmos"]', 1);
                """
            )
            conn.executemany(
                "INSERT INTO track_lyric_topics (track_id, topic_id, confidence) VALUES (?, ?, 1.0);",
                [(1, 101), (2, 101), (3, 101), (4, 101), (5, 102), (6, 102), (7, 103)],
            )
            conn.commit()

        info = fetch_topic_scope_info(101, db_path=db_path)
        assert info["id"] == 101
        assert info["name"] == "Lluvia Nocturna"
        assert info["macro_theme_id"] == 1
        assert info["track_ids"] == {1, 2, 3, 4}

        bundle = _get_rag_bundle(db_path=db_path, force_refresh=True)

        # 1. Solo sub-tema activo (sin macro-tema)
        tb_sub_only = LibraryAgentToolbox(
            bundle,
            db_path=db_path,
            macro_theme_id_default=None,
            topic_id_default=101,
        )
        res_sub_only = tb_sub_only.tool_search_tracks_hybrid({"limit": 20})
        assert {t["track_id"] for t in res_sub_only["tracks"]} == {1, 2, 3, 4}
        assert tb_sub_only.detected_filters.get("sub_topic") == "Lluvia Nocturna"
        assert "macro_themes" not in tb_sub_only.detected_filters

        # 2. Sub-tema + macro-tema: el sub-tema tiene prioridad estricta sobre macro_theme_id_default
        tb_sub_and_macro = LibraryAgentToolbox(
            bundle,
            db_path=db_path,
            macro_theme_id_default=1,
            topic_id_default=101,
        )
        res_sub_and_macro = tb_sub_and_macro.tool_search_tracks_hybrid({"limit": 20})
        assert {t["track_id"] for t in res_sub_and_macro["tracks"]} == {1, 2, 3, 4}
        assert tb_sub_and_macro.detected_filters.get("sub_topic") == "Lluvia Nocturna"

        # 3. Solo macro-tema (sin sub-tema): incluye tanto 101 como 102 del macro-tema 1
        tb_macro_only = LibraryAgentToolbox(
            bundle,
            db_path=db_path,
            macro_theme_id_default=1,
            topic_id_default=None,
        )
        res_macro_only = tb_macro_only.tool_search_tracks_hybrid({"limit": 20})
        assert {t["track_id"] for t in res_macro_only["tracks"]} == {1, 2, 3, 4, 5, 6}
        assert "sub_topic" not in tb_macro_only.detected_filters

        # 4. Sugerencias iniciales acotadas por topic_id=101 no deben mencionar artistas de otros sub-temas
        with llm_svc._SUGGESTION_HISTORY_LOCK:
            llm_svc._RECENT_SUGGESTION_KEYS.clear()
            llm_svc._RECENT_SUGGESTION_FAMILIES.clear()
        suggs = llm_svc.generate_initial_chat_suggestions(count=6, topic_id=101, db_path=db_path)
        joined_suggs = " || ".join(suggs["questions"])
        assert "Beta Blaze" not in joined_suggs
        assert "Gamma Orbit" not in joined_suggs


def test_parse_lrc_to_plain_and_lrclib_strips_timestamps() -> None:
    """Valida que parse_lrc_to_plain y _parse_lrclib_payload limpien tags [mm:ss.xx] y <mm:ss.xx> de plain_lyrics."""
    raw_enhanced = (
        "[ti:Test Track]\n"
        "[ar:Test Artist]\n"
        "[00:01.20]First line <00:02.10>with inline timing\n"
        "[00:05.00]\n"
        "\n"
        "[00:08.50][00:12.00]Second stanza line\n"
        "[00:15.10]Third line with enough words for validation\n"
        "[00:18.00]Fourth line closing the verse cleanly\n"
    )
    cleaned = parse_lrc_to_plain(raw_enhanced)
    assert cleaned == (
        "First line with inline timing\n\n"
        "Second stanza line\n"
        "Third line with enough words for validation\n"
        "Fourth line closing the verse cleanly"
    )

    payload = {
        "instrumental": False,
        "syncedLyrics": (
            "[00:00.69] You guys always hang around graveyards and scare people?\n"
            "[00:03.10] Hey we're just having a goof\n"
            "[00:26.53] More lines here to pass minimum lyric validation\n"
            "[00:30.00] Final verse line to keep total length sufficient\n"
        ),
        "plainLyrics": (
            "You guys always hang around graveyards and scare people?\n"
            "[00:03.10] Hey we're just having a goof\n"
            "[00:26.53] More lines here to pass minimum lyric validation\n"
            "[00:30.00] Final verse line to keep total length sufficient\n"
        ),
    }
    parsed = lyr_svc._parse_lrclib_payload(payload, title="Graveyard", artist="Danger Incorporated")
    assert parsed is not None
    assert parsed["found"] is True
    assert parsed["is_synced"] == 1
    assert "[00:03.10]" in parsed["synced_lrc"]
    assert "[00:03.10]" not in parsed["plain_lyrics"]
    assert "Hey we're just having a goof" in parsed["plain_lyrics"]


def test_lyrics_summary_matches_llm_candidate_filters() -> None:
    """Verifica que llm_pending y albums_eligible apliquen los mismos filtros que fetch_tracks/albums_for_lyrics_llm."""
    from database import fetch_albums_for_lyrics_llm, fetch_tracks_for_lyrics_llm

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_summary_filters.db"
        init_db(db_path)

        with get_db_connection(db_path) as conn:
            tracks_seed = [
                # 1. Pista con letra de <=15 chars (exactamente 15): NO debe contar en llm_pending
                (1, "E:/Test/short.flac", "01 - Slaughter.flac", "h1", "Slaughter", "Angelmaker", "Sanctum"),
                # 2-3. Álbum con 2 pistas que son la misma canción (Radio Edit + original) y letra idéntica: NO debe ser elegible
                (2, "E:/Test/bic1.flac", "01 - Sweat (Radio Edit).flac", "h2", "Sweat (Radio Edit)", "Bicurious", "Sweat LP"),
                (3, "E:/Test/bic2.flac", "02 - Sweat.flac", "h3", "Sweat", "Bicurious", "Sweat LP"),
                # 4-5. Álbum elegible real con 2 pistas únicas (>15 chars cada una): SÍ debe contar en llm_pending y albums_eligible
                (4, "E:/Test/ok1.flac", "01 - Dawn.flac", "h4", "Dawn", "Real Artist", "Real Album"),
                (5, "E:/Test/ok2.flac", "02 - Dusk.flac", "h5", "Dusk", "Real Artist", "Real Album"),
            ]
            for tid, fpath, fname, phash, title, artist, album in tracks_seed:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, ?, 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, 'Metal', 2024,
                        0, 'C minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        '{}', '{}', '{}',
                        '2026-11-19T12:00:00Z', '2026-11-19T12:00:00Z'
                    );
                    """,
                    (tid, fpath, fname, phash, title, artist, album),
                )
            conn.commit()

        dup_lyrics = "I have never heard anything like this before\nSomeone help me please"
        lyrics_rows = [
            (1, "This is the end"),  # 15 chars -> ignorada por fetch_tracks_for_lyrics_llm
            (2, dup_lyrics),
            (3, dup_lyrics),
            (4, "First unique verse with enough length to be analyzed by the LLM"),
            (5, "Second unique verse with enough length to be analyzed by the LLM"),
        ]
        for tid, lyr in lyrics_rows:
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="local_txt",
                language="en",
                is_synced=0,
                plain_lyrics=lyr,
                db_path=db_path,
            )

        # Marcamos 2, 3, 4, 5 como analizadas? Primero comprobamos pendientes antes de analizar 4 y 5:
        summ_before = get_lyrics_library_summary(db_path=db_path)
        tracks_cand = fetch_tracks_for_lyrics_llm(limit=50, force=False, db_path=db_path)
        albums_cand = fetch_albums_for_lyrics_llm(limit=50, force=False, db_path=db_path)
        assert summ_before["llm_pending"] == len(tracks_cand) == 4
        assert summ_before["albums_eligible"] == len(albums_cand) == 1
        assert albums_cand[0]["album_name"] == "Real Album"

        # Ahora marcamos como analizadas las pistas 2..5 (todas las procesables) y el único álbum elegible
        for tid in (2, 3, 4, 5):
            save_track_lyrics_llm_atomic(
                track_id=tid,
                llm_model="test-model",
                macro_theme_id=1,
                sub_topics=["Test"],
                summary="Resumen de prueba.",
                emotional_tone="Intenso",
                lyric_valence=0.0,
                poetic_density=0.5,
                key_quote="Test",
                embedding=None,
                db_path=db_path,
            )

        from database import save_album_lyrics_llm_atomic

        alb0 = albums_cand[0]
        save_album_lyrics_llm_atomic(
            artist_norm=alb0["artist_norm"],
            album_norm=alb0["album_norm"],
            artist_name=alb0["artist_name"],
            album_name=alb0["album_name"],
            year=2024,
            genre="Metal",
            llm_model="test-model",
            macro_theme_id=1,
            secondary_macro_theme_id=None,
            sub_topics=["Test"],
            concept_summary="Álbum de prueba.",
            narrative_arc="Arco de prueba.",
            emotional_progression="Constante",
            recurring_motifs=["test"],
            dominant_tone="Intenso",
            album_valence=0.0,
            cohesion_score=0.8,
            tracks_signature=alb0["tracks_signature"],
            track_links=[
                {"track_id": 4, "disc_num": 1, "track_num": 1, "role_in_album": "Inicio"},
                {"track_id": 5, "disc_num": 1, "track_num": 2, "role_in_album": "Final"},
            ],
            embedding=None,
            db_path=db_path,
        )

        # Solo queda la pista 1 (15 chars) sin analizar, y el álbum de Bicurious sin analizar
        summ_after = get_lyrics_library_summary(db_path=db_path)
        assert fetch_tracks_for_lyrics_llm(limit=50, force=False, db_path=db_path) == []
        assert fetch_albums_for_lyrics_llm(limit=50, force=False, db_path=db_path) == []
        assert summ_after["llm_pending"] == 0, f"Esperado llm_pending=0, obtenido {summ_after['llm_pending']}"
        assert summ_after["albums_analyzed"] == 1
        assert summ_after["albums_eligible"] == 1, f"Esperado albums_eligible=1, obtenido {summ_after['albums_eligible']}"


def test_genre_taxonomy_integration_in_lyrics_and_rag() -> None:
    """Verifica que la taxonomía de 2 niveles se integre en RAG (con hot-sync), chatbot y explorador."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_tax_lyrics_rag.db"
        init_db(db_path)

        tracks_seed = [
            (1, "E:/Test/t1.flac", "01.flac", "h1", "Iron Spiral", "Vortex Band", "Vortex", "Seen Live; Favorites", "Through the shadow of the storm we rise"),
            (2, "E:/Test/t2.flac", "02.flac", "h2", "Steel Echo", "Vortex Band", "Vortex", "Seen Live", "Broken machines collide in darkness"),
            (3, "E:/Test/t3.flac", "03.flac", "h3", "Velvet Mist", "Haze Collective", "Velvet Haze", "", "Floating in the shadow of neon lights"),
            (4, "E:/Test/t4.flac", "04.flac", "h4", "Glass Dream", "Haze Collective", "Velvet Haze", "Other", "Quiet rain over sleeping avenues"),
        ]
        with get_db_connection(db_path) as conn:
            for tid, fp, fn, ph, title, artist, album, raw_genre, _lyr in tracks_seed:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, ?, 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, ?, 2023,
                        0, 'A minor', 0,
                        'COMPLETED', 'NORMAL', 2,
                        '{"bpm": 124.0, "rms_energy_mean": 0.25, "tonal_mode": 0}', '{}', '{}',
                        '2026-11-19T12:00:00Z', '2026-11-19T12:00:00Z'
                    );
                    """,
                    (tid, fp, fn, ph, title, artist, album, raw_genre),
                )
            conn.commit()

        for tid, _fp, _fn, _ph, title, artist, _album, _raw_genre, lyr in tracks_seed:
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="local_txt",
                language="en",
                is_synced=0,
                plain_lyrics=lyr,
                db_path=db_path,
            )
            save_track_lyrics_llm_atomic(
                track_id=tid,
                llm_model="test-model",
                macro_theme_id=9,
                sub_topics=["sombra interior", "ciudad"],
                summary=f"Resumen de {title}: {lyr}",
                emotional_tone="Intenso",
                lyric_valence=-0.3,
                poetic_density=0.72,
                key_quote=lyr,
                embedding=compute_lyric_embedding(f"{artist} {title} {lyr}"),
                db_path=db_path,
            )

        save_album_lyrics_llm_atomic(
            artist_norm="haze collective",
            album_norm="velvet haze",
            artist_name="Haze Collective",
            album_name="Velvet Haze",
            year=2023,
            genre="",
            llm_model="test-model",
            macro_theme_id=9,
            secondary_macro_theme_id=None,
            sub_topics=["ensoñación urbana"],
            concept_summary="Álbum atmosférico nocturno.",
            narrative_arc="Del crepúsculo a la madrugada.",
            emotional_progression="Contemplativa",
            recurring_motifs=["neón", "lluvia"],
            dominant_tone="Etéreo",
            album_valence=-0.2,
            cohesion_score=0.88,
            tracks_signature="sig_velvet",
            track_links=[
                {"track_id": 3, "disc_num": 1, "track_num": 1, "role_in_album": "Apertura"},
                {"track_id": 4, "disc_num": 1, "track_num": 2, "role_in_album": "Cierre"},
            ],
            embedding=None,
            db_path=db_path,
        )

        # Pre-calentar bundle RAG antes de clasificar la taxonomía de géneros
        bundle_before = _get_rag_bundle(db_path=db_path)
        built_at_before = bundle_before["built_at"]

        # Clasificar ambos álbumes con la taxonomía de 2 niveles
        save_album_genre_taxonomy_atomic(
            album_group_key="vortex band::vortex",
            artist="Vortex Band",
            album="Vortex",
            raw_genres=["Seen Live", "Favorites"],
            macro_genre_id=1,
            macro_genre="Metal",
            clean_subgenres=["Progressive Metal", "Djent"],
            confidence=0.95,
            llm_model="test-model",
            rationale="Metal progresivo",
            track_ids=[1, 2],
            db_path=db_path,
        )
        save_album_genre_taxonomy_atomic(
            album_group_key="haze collective::velvet haze",
            artist="Haze Collective",
            album="Velvet Haze",
            raw_genres=[],
            macro_genre_id=14,
            macro_genre="Indie & Alternativo",
            clean_subgenres=["Shoegaze", "Dream Pop"],
            confidence=0.92,
            llm_model="test-model",
            rationale="Shoegaze etéreo",
            track_ids=[3, 4],
            db_path=db_path,
        )

        # Hot-sync: el bundle reutiliza matrices sin reconstruir desde cero
        bundle_after = _get_rag_bundle(db_path=db_path)
        assert bundle_after["built_at"] == built_at_before

        tb = LibraryAgentToolbox(bundle_after, db_path=db_path)

        res_metal = tb.tool_search_tracks_hybrid({"genres": ["Metal"], "limit": 10})
        assert {t["track_id"] for t in res_metal["tracks"]} == {1, 2}
        matched_out, _ = tb.build_matched_outputs()
        assert matched_out[0]["macro_genre_id"] == 1
        assert matched_out[0]["macro_genre"] == "Metal"
        assert matched_out[0]["clean_subgenres"] == ["Progressive Metal", "Djent"]

        res_indie = tb.tool_search_tracks_hybrid({"genres": ["Indie"], "limit": 10})
        assert {t["track_id"] for t in res_indie["tracks"]} == {3, 4}

        res_shoe = tb.tool_search_tracks_hybrid({"genres": ["Shoegaze"], "limit": 10})
        assert {t["track_id"] for t in res_shoe["tracks"]} == {3, 4}

        res_djent_tag = tb.tool_search_tracks_hybrid({"tags": ["Djent"], "limit": 10})
        assert {t["track_id"] for t in res_djent_tag["tracks"]} == {1, 2}

        prof_indie = tb.tool_get_entity_profile_and_stats({"entity_type": "genre", "entity_name": "Indie & Alternativo"})
        assert prof_indie["found"] is True
        assert prof_indie["track_count"] == 2
        assert prof_indie["top_genres"][0]["name"] == "Indie & Alternativo"
        assert {s["name"] for s in prof_indie["top_subgenres"]} == {"Shoegaze", "Dream Pop"}

        cmp_res = tb.tool_compare_library_entities({
            "entity_type": "genre",
            "entity_names": ["Metal", "Indie & Alternativo"],
        })
        assert all(p.get("found") for p in cmp_res["profiles"])
        assert len(cmp_res["pairwise_similarities"]) == 1

        # Explorador de BD (pistas, FTS + macro_genre_id, álbumes y detalle de pista)
        db_metal = search_lyrics_database_tracks(macro_genre_id=1, db_path=db_path)
        assert db_metal["total"] == 2
        assert {it["id"] for it in db_metal["items"]} == {1, 2}
        assert db_metal["items"][0]["macro_genre"] == "Metal"
        assert db_metal["items"][0]["clean_subgenres"] == ["Progressive Metal", "Djent"]

        db_fts_indie = search_lyrics_database_tracks(query="shadow", macro_genre_id=14, db_path=db_path)
        assert [it["id"] for it in db_fts_indie["items"]] == [3]

        alb_indie = fetch_lyric_albums(macro_genre_id=14, db_path=db_path)
        assert alb_indie["total"] == 1
        assert alb_indie["items"][0]["macro_genre_id"] == 14
        assert alb_indie["items"][0]["macro_genre"] == "Indie & Alternativo"
        assert alb_indie["items"][0]["clean_subgenres"] == ["Shoegaze", "Dream Pop"]

        det1 = fetch_track_lyrics_detail(1, db_path=db_path)
        assert det1 is not None
        assert det1["genre"] == "Seen Live; Favorites"
        assert det1["macro_genre_id"] == 1
        assert det1["macro_genre"] == "Metal"
        assert det1["clean_subgenres"] == ["Progressive Metal", "Djent"]


def test_extended_chat_templates_and_agent_signals() -> None:
    """Valida CLAP vectorial, brechas Plex×Last.fm, taxonomía, sub-tema, señales DSP/last_played y grafo Last.fm."""
    from datetime import datetime, timedelta, timezone

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_extended_chat.db"
        init_db(db_path)

        rng = np.random.default_rng(123)
        clap_shared = rng.normal(size=(512,)).astype(np.float32)
        clap_shared /= np.linalg.norm(clap_shared)
        clap_ortho = rng.normal(size=(512,)).astype(np.float32)
        clap_ortho -= np.dot(clap_ortho, clap_shared) * clap_shared
        clap_ortho /= np.linalg.norm(clap_ortho)

        e5_shared = rng.normal(size=(768,)).astype(np.float32)
        e5_shared /= np.linalg.norm(e5_shared)

        now_utc = datetime.now(timezone.utc)
        lp_recent = (now_utc - timedelta(days=5)).isoformat()
        lp_old = (now_utc - timedelta(days=450)).isoformat()

        # 16 pistas con variedad de señales para disparar los 5 bloques de familias y herramientas del agente
        # (id, title, artist, album, macro_id, sub_topics, valence, plays, rating, is_live, lp_at, bpb, mc, bs, hr, pr, ctv, lufs, crest, bpm, inten_rms, clap_vec, e5_vec, audio_llm)
        seeds = []
        for idx in range(1, 5):
            # Artista A ("Alpha Echo"): Metal / Prog Metal, algunas en directo y compás ternario, muchas escuchas sin rating
            seeds.append((
                idx, f"Iron Pulse {idx}", "Alpha Echo", "Prog Forge", 1, ["Ecos de Hierro"],
                -0.45, 12 if idx <= 3 else 0, 0.0 if idx <= 3 else 5.0,
                1 if idx <= 2 else 0, lp_recent if idx <= 3 else None,
                3 if idx <= 2 else 4, 0.42 if idx <= 2 else 0.12,
                0.45 if idx <= 2 else 0.98, 0.86, 0.28, 0.15 if idx <= 2 else 0.02,
                -18.0, 16.0, 145.0, 0.28, clap_shared, e5_shared if idx == 1 else None,
                {"primary_genre": "Metal", "subgenres": ["Progressive Metal"], "tags": ["djent-groove"], "critique_summary": "Guitarras polirrítmicas y mezcla abierta."} if idx == 1 else None,
            ))
        for idx in range(5, 9):
            # Artista B ("Beta Dawn"): Electrónica / Synthwave, valencia luminosa, comparte CLAP con Alpha Echo en idx 5..6
            seeds.append((
                idx, f"Neon Tide {idx}", "Beta Dawn", "Solar Grid", 1, ["Ecos de Hierro"] if idx == 5 else ["Luz Urbana"],
                0.45, 0 if idx <= 6 else 10, 4.8 if idx <= 6 else 0.0,
                0, lp_old if idx >= 7 else None,
                4, 0.10, 0.98, 0.55, 0.30, 0.03,
                -11.0, 10.0, 92.0, 0.11, clap_shared if idx <= 6 else clap_ortho, e5_shared if idx == 7 else None,
                None,
            ))
        for idx in range(9, 13):
            # Artista C ("Gamma Mist"): Metal / Doom Metal, vecino Last.fm de Alpha Echo con 0 escuchas
            seeds.append((
                idx, f"Velvet Ash {idx}", "Gamma Mist", "Heavy Mist", 1, ["Sombra Lunar"],
                -0.55, 0, 2.0 if idx <= 11 else 0.0,
                1 if idx == 9 else 0, None,
                3 if idx == 9 else 4, 0.38 if idx == 9 else 0.14,
                0.42 if idx == 9 else 0.90, 0.85, 0.12, 0.14 if idx == 9 else 0.04,
                -17.5, 15.5, 78.0, 0.14, clap_ortho, None,
                None,
            ))
        for idx in range(13, 17):
            # Artista D ("Delta Sky"): Rock / Post-Rock, más pistas para escenas/tags y contraste Plex
            seeds.append((
                idx, f"Skyline {idx}", "Delta Sky", "Open Air", 4, ["Horizonte"],
                0.35, 8 if idx <= 14 else 0, 0.0 if idx <= 14 else 4.9,
                0, lp_recent if idx == 13 else (lp_old if idx == 14 else None),
                5 if idx == 15 else 4, 0.40 if idx == 15 else 0.15,
                0.46 if idx == 15 else 0.98, 0.88, 0.27, 0.13 if idx == 15 else 0.03,
                -18.5, 16.5, 118.0, 0.20, clap_ortho, None,
                None,
            ))

        with get_db_connection(db_path) as conn:
            for row_s in seeds:
                (
                    tid, title, artist, album, macro_id, subs, val, plays, rating,
                    is_live_v, lp_at, bpb, mc, bs, hr, pr, ctv, lufs, crest, bpm, rms,
                    clap_v, e5_v, audio_llm_obj
                ) = row_s
                sm = {
                    "bpm": bpm,
                    "rms_energy_mean": rms,
                    "duration_sec": 240.0,
                    "tonal_mode": 0 if val < 0 else 1,
                    "dynamic_range_db": 15.5 if lufs <= -16.0 else 8.0,
                    "crest_factor_db": crest,
                    "lufs_integrated_approx": lufs,
                    "beats_per_bar": bpb,
                    "meter_complexity": mc,
                    "beat_stability": bs,
                    "harmonic_ratio": hr,
                    "percussive_ratio": pr,
                    "clap_temporal_variation": ctv,
                    "onset_density_per_sec": 3.5,
                }
                ext_meta: dict = {
                    "status": "ENRICHED",
                    "combined_tags": [{"name": "nocturnal atmosphere"}, {"name": "Seen Live"}],
                }
                if audio_llm_obj:
                    ext_meta["audio_llm"] = audio_llm_obj
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        user_play_count, last_played_at, user_rating, file_added_at,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        deep_embedding_blob, analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, ?, 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, 'Seen Live', 2022,
                        0, 'A minor', ?,
                        ?, ?, ?, '2025-05-01T12:00:00Z',
                        'COMPLETED', 'DEEP', 3,
                        ?, '{}', ?,
                        ?, '2026-11-20T12:00:00Z', '2026-11-20T12:00:00Z'
                    );
                    """,
                    (
                        tid, f"E:/Test/ext_{tid}.flac", f"ext_{tid}.flac", f"eh_{tid}",
                        title, artist, album, is_live_v, plays, lp_at, rating,
                        json.dumps(sm), json.dumps(ext_meta),
                        clap_v.astype(np.float32).tobytes(),
                    ),
                )
            conn.executemany(
                """
                INSERT INTO lastfm_similar_artists (seed_artist_norm, seed_artist, similar_artist_norm, similar_artist, match_score, fetched_at)
                VALUES (?, ?, ?, ?, ?, '2026-11-20T12:00:00Z');
                """,
                [
                    ("alpha echo", "Alpha Echo", "gamma mist", "Gamma Mist", 0.82),
                    ("alpha echo", "Alpha Echo", "beta dawn", "Beta Dawn", 0.45),
                    ("alpha echo", "Alpha Echo", "ghost external band", "Ghost External Band", 0.95),
                ],
            )
            conn.executemany(
                """
                INSERT INTO lastfm_similar_tracks (seed_artist_norm, seed_title_norm, seed_artist, seed_title, similar_artist_norm, similar_title_norm, similar_artist, similar_title, match_score, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '2026-11-20T12:00:00Z');
                """,
                [
                    ("alpha echo", "iron pulse 1", "Alpha Echo", "Iron Pulse 1", "gamma mist", "velvet ash 9", "Gamma Mist", "Velvet Ash 9", 0.76),
                    ("alpha echo", "iron pulse 1", "Alpha Echo", "Iron Pulse 1", "ghost external band", "phantom track", "Ghost External Band", "Phantom Track", 0.90),
                ],
            )
            conn.commit()

        for row_s in seeds:
            tid, title, artist, _alb, macro_id, subs, val, _pl, _rt, _lv, _lp, _bpb, _mc, _bs, _hr, _pr, _ctv, _lf, _cr, _bpm, _rms, _cv, e5_v, _al = row_s
            lyr_txt = f"Versos profundos de {title} sobre {subs[0]} en la noche infinita"
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="local_txt",
                language="es",
                is_synced=0,
                plain_lyrics=lyr_txt,
                db_path=db_path,
            )
            emb_vec = e5_v if e5_v is not None else compute_lyric_embedding(f"{artist} {title} {subs[0]}")
            save_track_lyrics_llm_atomic(
                track_id=tid,
                llm_model="test-model",
                macro_theme_id=macro_id,
                sub_topics=subs,
                summary=f"Resumen de {title}",
                emotional_tone="Melancólico" if val < 0 else "Luminoso",
                lyric_valence=val,
                poetic_density=0.72,
                key_quote=lyr_txt,
                embedding=emb_vec,
                db_path=db_path,
            )

        with get_db_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO lyric_topics (id, name, normalized_name, macro_theme_id, description, keywords_json, track_count)
                VALUES (201, 'Ecos de Hierro', 'ecos de hierro', 1, 'Hierro y memoria', '["hierro"]', 5);
                """
            )
            conn.executemany(
                "INSERT INTO track_lyric_topics (track_id, topic_id, confidence) VALUES (?, 201, 1.0);",
                [(1,), (2,), (3,), (4,), (5,)],
            )
            conn.commit()

        save_album_genre_taxonomy_atomic(
            album_group_key="alpha echo::prog forge",
            artist="Alpha Echo",
            album="Prog Forge",
            raw_genres=["Seen Live"],
            macro_genre_id=1,
            macro_genre="Metal",
            clean_subgenres=["Progressive Metal", "Technical Metal"],
            confidence=0.95,
            llm_model="test-model",
            rationale="Metal progresivo",
            track_ids=[1, 2, 3, 4],
            db_path=db_path,
        )
        save_album_genre_taxonomy_atomic(
            album_group_key="beta dawn::solar grid",
            artist="Beta Dawn",
            album="Solar Grid",
            raw_genres=["Seen Live"],
            macro_genre_id=5,
            macro_genre="Electrónica",
            clean_subgenres=["Synthwave"],
            confidence=0.92,
            llm_model="test-model",
            rationale="Synthwave",
            track_ids=[5, 6, 7, 8],
            db_path=db_path,
        )
        save_album_genre_taxonomy_atomic(
            album_group_key="gamma mist::heavy mist",
            artist="Gamma Mist",
            album="Heavy Mist",
            raw_genres=["Seen Live"],
            macro_genre_id=1,
            macro_genre="Metal",
            clean_subgenres=["Doom Metal"],
            confidence=0.93,
            llm_model="test-model",
            rationale="Doom Metal",
            track_ids=[9, 10, 11, 12],
            db_path=db_path,
        )
        save_album_genre_taxonomy_atomic(
            album_group_key="delta sky::open air",
            artist="Delta Sky",
            album="Open Air",
            raw_genres=["Seen Live"],
            macro_genre_id=2,
            macro_genre="Rock",
            clean_subgenres=["Post-Rock"],
            confidence=0.91,
            llm_model="test-model",
            rationale="Post-Rock",
            track_ids=[13, 14, 15, 16],
            db_path=db_path,
        )

        bundle = _get_rag_bundle(db_path=db_path, force_refresh=True)
        # Hot-sync del grafo Last.fm: solo aterriza en artistas/pistas reales de la biblioteca
        lfm_art_nb = bundle.get("lastfm_artist_neighbors") or {}
        assert "Alpha Echo" in lfm_art_nb
        nb_names = [n for n, _ in lfm_art_nb["Alpha Echo"]]
        assert "Gamma Mist" in nb_names
        assert "Ghost External Band" not in nb_names
        lfm_tr_nb = bundle.get("lastfm_track_neighbors") or {}
        assert 1 in lfm_tr_nb
        assert any(tid == 9 for tid, _ in lfm_tr_nb[1])

        # Familias globales: comprobar los bloques nuevos y ausencia de "Seen Live"
        fams = llm_svc._build_initial_suggestion_families(
            bundle=bundle,
            corpus=bundle["corpus"],
            emb_matrix=bundle["emb_matrix"],
            active_items=bundle["corpus"],
        )
        fam_ids = {fid: cands for _g, fid, _k, cands in fams}
        assert "clap_sonic_twins_lyric_contrast" in fam_ids
        assert "clap_cross_macro_genre_twins" in fam_ids
        assert "vector_negative_artist_alchemy" in fam_ids
        assert "vector_energy_or_theme_shift" in fam_ids
        assert "unrated_lastfm_heavyweights" in fam_ids
        assert "plex_5star_forgotten_rotation" in fam_ids
        assert "plex_rating_polarization" in fam_ids
        assert "subgenre_duel_within_macro" in fam_ids
        assert "external_tag_scene_spotlight" in fam_ids
        assert "recent_play_rotation_dna" in fam_ids
        assert "dormant_favorites_hiatus" in fam_ids
        assert "live_recordings_spotlight" in fam_ids
        assert "odd_meter_and_rhythmic_complexity" in fam_ids
        assert "progressive_structural_journeys" in fam_ids
        assert "audio_lab_analyzed_spotlight" in fam_ids
        assert "lastfm_graph_library_bridge" in fam_ids
        assert "lastfm_graph_unplayed_neighbor" in fam_ids
        assert "lastfm_track_graph_pair" in fam_ids

        all_q_blob = " || ".join(q for _g, _fid, _k, cs in fams for q, _t in cs)
        assert "Seen Live" not in all_q_blob

        # Ámbito de sub-tema (topic_id=201): activa subtopic_scope y aísla fuera de ámbito
        with llm_svc._SUGGESTION_HISTORY_LOCK:
            llm_svc._RECENT_SUGGESTION_KEYS.clear()
            llm_svc._RECENT_SUGGESTION_FAMILIES.clear()
        t_info = fetch_topic_scope_info(201, db_path=db_path)
        fams_sub = llm_svc._build_initial_suggestion_families(
            bundle=bundle,
            corpus=bundle["corpus"],
            emb_matrix=bundle["emb_matrix"],
            active_items=[x for x in bundle["corpus"] if int(x["id"]) in t_info["track_ids"]],
            topic_track_ids=t_info["track_ids"],
            topic_info=t_info,
        )
        sub_kinds = {k for _g, _fid, k, _cs in fams_sub}
        assert "subtopic_scope" in sub_kinds
        suggs_sub = llm_svc.generate_initial_chat_suggestions(count=6, topic_id=201, db_path=db_path)
        joined_sub = " || ".join(suggs_sub["questions"])
        assert "Gamma Mist" not in joined_sub
        assert "Delta Sky" not in joined_sub

        # Herramientas del agente sobre las nuevas señales
        tb = LibraryAgentToolbox(bundle, db_path=db_path)
        assert {t["track_id"] for t in tb.tool_search_tracks_hybrid({"is_live": True, "limit": 10})["tracks"]} == {1, 2, 9}
        assert {t["track_id"] for t in tb.tool_search_tracks_hybrid({"odd_or_ternary_meter": True, "limit": 10})["tracks"]} == {1, 2, 9, 15}
        assert {t["track_id"] for t in tb.tool_search_tracks_hybrid({"structural_variation_min": 0.12, "limit": 10})["tracks"]} == {1, 2, 9, 15}
        assert {t["track_id"] for t in tb.tool_search_tracks_hybrid({"has_audio_llm_notes": True, "limit": 10})["tracks"]} == {1}
        assert {t["track_id"] for t in tb.tool_search_tracks_hybrid({"last_played_within_days": 30, "limit": 10})["tracks"]} == {1, 2, 3, 13}
        assert {t["track_id"] for t in tb.tool_search_tracks_hybrid({"not_played_since_days": 365, "limit": 10})["tracks"]} == {7, 8, 14}
        assert {t["track_id"] for t in tb.tool_search_tracks_hybrid({"only_favorites": True, "max_play_count": 0, "limit": 10})["tracks"]} == {4, 5, 6, 15, 16}

        res_recent_lp = tb.tool_search_tracks_hybrid({"sort_by": "recently_played", "limit": 16})
        assert res_recent_lp["tracks"][0]["track_id"] in {1, 2, 3, 13}
        res_prog = tb.tool_search_tracks_hybrid({"sort_by": "most_progressive", "limit": 5})
        assert res_prog["tracks"][0]["track_id"] in {1, 2}

        prof_art = tb.tool_get_entity_profile_and_stats({"entity_type": "artist", "entity_name": "Alpha Echo"})
        assert prof_art["found"] is True
        assert prof_art["live_tracks_count"] == 2
        assert prof_art["unrated_played_count"] == 3
        assert prof_art["audio_lab_analyzed_count"] == 1
        assert any(n["artist"] == "Gamma Mist" for n in prof_art.get("lastfm_library_neighbors", []))
        assert all(n["artist"] != "Ghost External Band" for n in prof_art.get("lastfm_library_neighbors", []))

        tb_sub = LibraryAgentToolbox(bundle, db_path=db_path, topic_id_default=201)
        prof_sub = tb_sub.tool_get_entity_profile_and_stats({"entity_type": "sub_topic", "entity_name": ""})
        assert prof_sub["found"] is True
        assert prof_sub["track_count"] == 5
        assert "parent_macro_comparison" in prof_sub
        assert prof_sub["parent_macro_comparison"]["parent_macro_theme_id"] == 1

        sim_lfm = tb.tool_find_similar_or_contrasting_music({
            "seed_artists": ["Alpha Echo"],
            "similarity_dimension": "lastfm_collab",
            "exclude_seed_artists": True,
            "limit": 10,
        })
        assert sim_lfm["used_lastfm_graph"] is True
        assert any(t.get("lastfm_neighbor") is True and t["artist"] == "Gamma Mist" for t in sim_lfm["tracks"])


def test_genius_lookup_and_manual_lyrics_editor() -> None:
    import database as db_mod
    import httpx
    from services.lyrics_service import (
        build_genius_web_search_url,
        clean_pasted_lyrics_text,
        lookup_genius_song_metadata,
        save_manual_track_lyrics,
    )

    # 1. Limpieza inteligente de cabeceras y ruido típico copiado de Genius
    dirty_genius = (
        "2 Contributors\n"
        "Translations\n"
        "English\n"
        "Español\n"
        "Kebab Lyrics\n"
        "Tema viral de Lory Money lanzado en su mixtape… Read More\n"
        "[Estribillo]\n"
        "Dame un kebab, quiero un kebab\n"
        "Con salsa blanca y mucho picante ya\n"
        "You might also like\n"
        "See Lory Money LiveGet tickets as low as $45\n"
        "Paso por el barrio buscando cena\n"
        "Que el hambre aprieta cuando cae la pena12Embed\n"
    )
    cleaned = clean_pasted_lyrics_text(dirty_genius, strip_genius_noise=True)
    assert cleaned["lyrics_status"] == "found"
    assert cleaned["is_synced"] == 0
    assert cleaned["language"] == "es"
    assert "Contributors" not in cleaned["plain_lyrics"]
    assert "Translations" not in cleaned["plain_lyrics"]
    assert "You might also like" not in cleaned["plain_lyrics"]
    assert "Get tickets" not in cleaned["plain_lyrics"]
    assert "Embed" not in cleaned["plain_lyrics"]
    assert "Kebab Lyrics" not in cleaned["plain_lyrics"]
    assert "[Estribillo]" in cleaned["plain_lyrics"]
    assert "cuando cae la pena" in cleaned["plain_lyrics"]

    # También respeta .LRC sincronizado
    lrc_pasted = (
        "[00:05.10]Dame un kebab\n"
        "[00:08.50]Con mucha salsa blanca\n"
        "[00:12.00]En la esquina del barrio\n"
    )
    cleaned_lrc = clean_pasted_lyrics_text(lrc_pasted, strip_genius_noise=True)
    assert cleaned_lrc["lyrics_status"] == "synced"
    assert cleaned_lrc["is_synced"] == 1
    assert "[00:05.10]" in cleaned_lrc["synced_lrc"]
    assert "[00:05.10]" not in cleaned_lrc["plain_lyrics"]

    # 2. Genius lookup sin token vs con token (HTTP mockeado, nunca scraping HTML)
    assert "Lory%20Money%20Kebab" in build_genius_web_search_url("Lory Money", "Kebab")
    no_tok = asyncio.run(
        lookup_genius_song_metadata("Lory Money", "Kebab", track_id=300, access_token="")
    )
    assert no_tok["has_token"] is False
    assert no_tok["matched"] is False
    assert no_tok["search_url"].startswith("https://genius.com/search?q=")

    def _mock_genius_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.genius.com"
        assert request.headers.get("Authorization") == "Bearer test_genius_tok_123456"
        return httpx.Response(
            200,
            json={
                "response": {
                    "hits": [
                        {
                            "type": "song",
                            "result": {
                                "id": 9991,
                                "title": "Kebab",
                                "artist_names": "Genius Traducciones al Español",
                                "primary_artist": {"name": "Genius Traducciones al Español"},
                                "url": "https://genius.com/Genius-traducciones-kebab-lyrics",
                                "lyrics_state": "complete",
                            },
                        },
                        {
                            "type": "song",
                            "result": {
                                "id": 4567,
                                "title": "Kebab",
                                "artist_names": "Lory Money",
                                "primary_artist": {"name": "Lory Money"},
                                "url": "https://genius.com/Lory-money-kebab-lyrics",
                                "lyrics_state": "complete",
                            },
                        },
                    ]
                }
            },
        )

    async def _run_mock_genius() -> dict:
        transport = httpx.MockTransport(_mock_genius_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await lookup_genius_song_metadata(
                "LORY MONEY",
                "KEBAB",
                track_id=300,
                access_token="test_genius_tok_123456",
                client=client,
            )

    with_tok = asyncio.run(_run_mock_genius())
    assert with_tok["has_token"] is True
    assert with_tok["matched"] is True
    assert with_tok["genius_song_id"] == 4567
    assert with_tok["genius_url"] == "https://genius.com/Lory-money-kebab-lyrics"

    # 3. Persistencia manual, archivo sidecar, protección frente a force=True y endpoints FastAPI
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "test_manual_genius.db"
        _seed_sample_tracks(db_path)

        audio2 = tmp / "lory_kebab.mp3"
        audio2.write_bytes(b"stub")
        with get_db_connection(db_path) as conn:
            conn.execute("UPDATE tracks SET file_path = ?, artist = 'Lory Money', title = 'Kebab' WHERE id = 2;", (str(audio2),))
            conn.commit()

        saved_manual = save_manual_track_lyrics(
            track_id=2,
            lyrics_text=dirty_genius,
            clean_genius_noise=True,
            save_sidecar=True,
            db_path=db_path,
        )
        assert saved_manual["source"] == "manual"
        assert saved_manual["lyrics_status"] == "found"
        sidecar_txt = tmp / "lory_kebab.txt"
        assert sidecar_txt.exists()
        assert "Dame un kebab" in sidecar_txt.read_text(encoding="utf-8")

        # fetch_tracks_for_lyrics_capture(force=True) debe proteger letras source='manual'
        batch_candidates = db_mod.fetch_tracks_for_lyrics_capture(limit=50, force=True, db_path=db_path)
        assert all(int(c["id"]) != 2 for c in batch_candidates)

        # capture_single_track sin hallazgos remotos no debe sobrescribir la letra manual existente
        orch = LyricsCaptureOrchestrator(db_path=db_path)
        sidecar_txt.unlink()  # quitar sidecar para que no lo tome como local_txt y pruebe la protección
        preserved = asyncio.run(orch.capture_single_track(2, use_lrclib=False))
        assert preserved["found"] is True
        assert preserved["source"] == "manual"

        # Probar rutas FastAPI: /api/settings/lyrics, /api/tracks/{id}/lyrics/genius-lookup, PUT /api/tracks/{id}/lyrics
        orig_db_path = db_mod.DB_PATH
        orig_llm_db = llm_svc.DB_PATH
        orig_lyr_db = lyr_svc.DB_PATH
        orig_main_fetch_track = backend_main.fetch_track_by_id
        orig_main_fetch_detail = backend_main.fetch_track_lyrics_detail
        orig_main_lookup = backend_main.lookup_genius_song_metadata
        orig_main_save_manual = backend_main.save_manual_track_lyrics
        orig_main_get_settings = backend_main.get_lyrics_settings
        orig_main_update_settings = backend_main.update_lyrics_settings
        orig_main_probe = backend_main.probe_ollama_server
        try:
            db_mod.DB_PATH = db_path
            llm_svc.DB_PATH = db_path
            lyr_svc.DB_PATH = db_path
            def _fetch_track_from_tmp(tid: int):
                with get_db_connection(db_path) as c:
                    r = c.execute("SELECT id, title, artist, album FROM tracks WHERE id = ?;", (tid,)).fetchone()
                    return dict(r) if r else None

            backend_main.fetch_track_by_id = _fetch_track_from_tmp
            backend_main.fetch_track_lyrics_detail = lambda tid: db_mod.fetch_track_lyrics_detail(tid, db_path=db_path)
            backend_main.lookup_genius_song_metadata = lambda **kw: lookup_genius_song_metadata(
                access_token="", **kw
            )
            backend_main.save_manual_track_lyrics = lambda **kw: save_manual_track_lyrics(
                db_path=db_path, **kw
            )
            mem_genius_token = {"val": ""}

            def _get_settings():
                tok = mem_genius_token["val"]
                masked = f"{tok[:4]}...{tok[-4:]}" if len(tok) >= 10 else ("Configurado" if tok else "")
                return {
                    "llm_backend": "ollama",
                    "ollama_base_url": "http://localhost:1234/v1",
                    "ollama_model": "qwen/qwen3.5-9b",
                    "context_window": 65536,
                    "has_genius_token": bool(tok),
                    "genius_token_masked": masked,
                }

            backend_main.get_lyrics_settings = _get_settings

            def _upd_settings(**kw):
                if kw.get("genius_access_token") is not None:
                    mem_genius_token["val"] = kw["genius_access_token"].strip()
                return _get_settings()

            backend_main.update_lyrics_settings = _upd_settings
            backend_main.probe_ollama_server = lambda *a, **kw: (True, ["qwen/qwen3.5-9b"])

            with TestClient(backend_main.app) as client:
                r_set = client.post(
                    "/api/settings/lyrics",
                    json={"genius_access_token": "secret_genius_token_9876"},
                )
                assert r_set.status_code == 200
                body_set = r_set.json()
                assert body_set["has_genius_token"] is True
                assert body_set["genius_token_masked"] == "secr...9876"

                r_gen = client.get("/api/tracks/2/lyrics/genius-lookup")
                assert r_gen.status_code == 200
                assert "genius.com/search" in r_gen.json()["search_url"]

                r_put = client.put(
                    "/api/tracks/1/lyrics",
                    json={
                        "lyrics_text": dirty_genius,
                        "clean_genius_noise": True,
                        "save_sidecar": False,
                    },
                )
                assert r_put.status_code == 200
                put_data = r_put.json()
                assert put_data["source"] == "manual"
                assert put_data["lyrics_status"] == "found"
                assert "Dame un kebab" in put_data["plain_lyrics"]
                assert "12Embed" not in put_data["plain_lyrics"]

                r_inst = client.put(
                    "/api/tracks/1/lyrics",
                    json={"lyrics_text": "", "mark_instrumental": True},
                )
                assert r_inst.status_code == 200
                assert r_inst.json()["lyrics_status"] == "instrumental"
                assert r_inst.json()["source"] == "manual_instrumental"
        finally:
            db_mod.DB_PATH = orig_db_path
            llm_svc.DB_PATH = orig_llm_db
            lyr_svc.DB_PATH = orig_lyr_db
            backend_main.fetch_track_by_id = orig_main_fetch_track
            backend_main.fetch_track_lyrics_detail = orig_main_fetch_detail
            backend_main.lookup_genius_song_metadata = orig_main_lookup
            backend_main.save_manual_track_lyrics = orig_main_save_manual
            backend_main.get_lyrics_settings = orig_main_get_settings
            backend_main.update_lyrics_settings = orig_main_update_settings
            backend_main.probe_ollama_server = orig_main_probe


def test_neutral_impersonal_chat_suggestion_templates() -> None:
    """Verifica que todas las plantillas de chat usen tono neutro e impersonal sin tutear ni hablar en 1.ª persona."""
    personal_re = re.compile(
        r"\b(tú|tu|tus|tienes|escuchabas|has|añadiste|incorporaste|sumaste|acumulas|"
        r"tuvieras|prefieres|repites|quiero|mi|mis|te|me)\b|"
        r"muéstrame|recomiéndame|llévame|analízame|"
        r"(?:^|[¿¡,;]\s*)escuchas\b|\bescuchas\s+(?:mucho|a\b)",
        flags=re.IGNORECASE,
    )

    def _assert_neutral(text: str, source_label: str) -> None:
        m = personal_re.search(text)
        assert not m, f"Tono personal detectado ({m.group(0)!r}) en {source_label}: {text!r}"

    # 1. Sugerencias por defecto
    for q in llm_svc._DEFAULT_CHAT_SUGGESTIONS:
        _assert_neutral(q, "_DEFAULT_CHAT_SUGGESTIONS")

    # 2. Familias iniciales + extendidas (con todas las señales activadas)
    rng = np.random.default_rng(77)
    base_e5 = rng.normal(size=(768,)).astype(np.float32)
    base_e5 /= np.linalg.norm(base_e5)
    base_clap = rng.normal(size=(512,)).astype(np.float32)
    base_clap /= np.linalg.norm(base_clap)

    corpus = []
    e5_rows = []
    clap_rows = []
    specs = [
        ("Aurora Boreal", "Vientos del Sur", 1998, "Rock", "Progressive Rock", "es", 1, "8A", 340.0, 1300.0, 128.0, 0.22, -0.45, 0.78, 5.0, 35, "Nostálgico", ["memoria", "viaje"], "2020-02-10", "2025-11-10", True, 19.0, 0.14, 0.36, "Producción analógica"),
        ("Aurora Boreal", "Vientos del Sur", 1998, "Rock", "Post-Rock", "es", 0, "8A", 130.0, 2900.0, 90.0, 0.10, 0.42, 0.72, 0.0, 18, "Luminoso", ["esperanza", "viaje"], "2020-02-10", "2025-10-15", False, 15.0, 0.05, 0.10, ""),
        ("Aurora Boreal", "Vientos del Sur", 1998, "Rock", "Progressive Rock", "es", 0, "8A", 210.0, 2100.0, 110.0, 0.15, -0.35, 0.68, 4.5, 0, "Melancólico", ["memoria"], "2020-02-10", "", True, 16.0, 0.12, 0.34, ""),
        ("Aurora Boreal", "Horizonte Nuevo", 2018, "Rock", "Post-Rock", "es", 1, "9B", 360.0, 1400.0, 145.0, 0.25, 0.55, 0.80, 0.0, 0, "Esperanzador", ["futuro", "viaje"], "2025-10-05", "", False, 6.0, 0.04, 0.10, ""),
        ("Aurora Boreal", "Horizonte Nuevo", 2018, "Rock", "Art Rock", "es", 1, "9B", 200.0, 2750.0, 88.0, 0.08, 0.48, 0.74, 0.0, 12, "Sereno", ["futuro"], "2025-10-05", "2025-11-01", False, 12.0, 0.03, 0.10, ""),
        ("Aurora Boreal", "Horizonte Nuevo", 2018, "Rock", "Art Rock", "es", 0, "9B", 115.0, 1500.0, 74.0, 0.09, -0.50, 0.71, 2.0, 0, "Melancólico", ["soledad"], "2025-10-05", "", False, 10.0, 0.03, 0.10, ""),
        ("Neon Ghosts", "City Pulse", 1996, "Electrónica", "Synthpop", "en", 0, "8A", 310.0, 1450.0, 132.0, 0.24, 0.35, 0.75, 5.0, 40, "Euforia", ["noche", "viaje"], "2021-05-20", "2023-01-12", True, 5.8, 0.13, 0.35, "Sintetizadores cálidos"),
        ("Neon Ghosts", "City Pulse", 1996, "Electrónica", "Darkwave", "en", 1, "5A", 140.0, 2800.0, 92.0, 0.11, -0.38, 0.66, 4.5, 0, "Irónico", ["noche"], "2021-05-20", "", False, 9.0, 0.04, 0.10, ""),
        ("Neon Ghosts", "City Pulse", 1996, "Electrónica", "Synthpop", "en", 0, "5A", 240.0, 2850.0, 125.0, 0.21, -0.42, 0.73, 0.0, 8, "Sombrío", ["soledad", "noche"], "2021-05-20", "2025-11-05", False, 6.0, 0.04, 0.10, ""),
        ("Neon Ghosts", "City Pulse", 1996, "Electrónica", "Darkwave", "en", 1, "5A", 195.0, 1400.0, 84.0, 0.09, 0.38, 0.69, 2.0, 0, "Nostálgico", ["memoria"], "2021-05-20", "", False, 11.0, 0.04, 0.10, ""),
        ("Solar Flare", "Desert Echoes", 2022, "Metal", "Post-Metal", "en", 1, "8A", 410.0, 1500.0, 76.0, 0.09, 0.44, 0.82, 0.0, 0, "Contemplativo", ["naturaleza", "viaje"], "2025-10-10", "", False, 18.5, 0.15, 0.38, ""),
        ("Solar Flare", "Desert Echoes", 2022, "Metal", "Doom Metal", "en", 0, "8A", 350.0, 2700.0, 142.0, 0.23, -0.40, 0.79, 0.0, 14, "Melancólico", ["naturaleza", "soledad"], "2025-10-10", "2025-11-08", False, 17.0, 0.12, 0.33, ""),
        ("Solar Flare", "Desert Echoes", 2022, "Metal", "Post-Metal", "en", 0, "8A", 120.0, 2650.0, 95.0, 0.11, -0.32, 0.67, 5.0, 22, "Nostálgico", ["memoria"], "2025-10-10", "2023-03-01", False, 14.5, 0.05, 0.10, ""),
        ("Solar Flare", "Desert Echoes", 2022, "Metal", "Doom Metal", "en", 1, "8A", 220.0, 1450.0, 122.0, 0.20, 0.31, 0.71, 2.5, 0, "Esperanzador", ["futuro"], "2025-10-10", "", False, 15.0, 0.05, 0.10, ""),
        ("Vortex Echo", "Glass Horizon", 1995, "Rock", "Indie Rock", "es", 0, "8A", 180.0, 1600.0, 130.0, 0.22, -0.30, 0.72, 4.5, 1, "Nostálgico", ["viaje"], "2025-10-12", "2023-04-01", True, 18.2, 0.11, 0.34, ""),
        ("Vortex Echo", "Glass Horizon", 1995, "Rock", "Indie Rock", "es", 1, "8A", 170.0, 1550.0, 90.0, 0.12, 0.30, 0.70, 0.0, 0, "Luminoso", ["esperanza"], "2025-10-12", "", False, 16.0, 0.03, 0.10, ""),
    ]
    for idx, (art, alb, yr, mg, sg, lang, mode, cam, dur, cent, bpm, rms, val, poet, rating, plays, tone, subs, added, played_at, is_live, dr_db, c_var, m_comp, alab) in enumerate(specs, start=1):
        macro_id = ((idx - 1) % 5) + 1
        ev = base_e5.copy() if idx in (1, 11) else rng.normal(size=(768,)).astype(np.float32)
        ev /= np.linalg.norm(ev)
        cv = base_clap.copy() if idx in (1, 12) else rng.normal(size=(512,)).astype(np.float32)
        cv /= np.linalg.norm(cv)
        e5_rows.append(ev)
        clap_rows.append(cv)
        corpus.append({
            "id": idx,
            "title": f"Canción {idx} Horizonte",
            "artist": art,
            "album": alb,
            "year": yr,
            "genre": sg,
            "macro_genre_id": 1 if mg == "Metal" else (2 if mg == "Rock" else 5),
            "macro_genre": mg,
            "clean_subgenres": [sg],
            "external_tags": ["atmospheric", "melancholic", "cinematic"],
            "language": lang,
            "tonal_mode": mode,
            "camelot_code": cam,
            "duration_sec": dur,
            "spectral_centroid_mean": cent,
            "bpm": bpm,
            "rms_energy_mean": rms,
            "dynamic_range_db": dr_db,
            "onset_density_per_sec": 6.2 if bpm >= 130 else 3.0,
            "beat_stability": 0.40 if mode == 0 else 0.98,
            "harmonic_ratio": 0.88 if mode == 0 else 0.60,
            "percussive_ratio": 0.30 if mode == 1 else 0.12,
            "lufs_integrated_approx": -17.5 if dr_db >= 14 else -8.0,
            "crest_factor_db": 15.0 if dr_db >= 14 else 8.0,
            "clap_temporal_variation": c_var,
            "meter_complexity": m_comp,
            "beats_per_bar": 3 if m_comp >= 0.32 else 4,
            "is_live": is_live,
            "audio_llm_summary": alab,
            "lyric_valence": val,
            "poetic_density": poet,
            "user_rating": rating,
            "user_play_count": plays,
            "emotional_tone": tone,
            "sub_topics": subs,
            "macro_theme_id": macro_id,
            "macro_theme_name": llm_svc.MACRO_THEME_BY_ID[macro_id]["name"],
            "key_quote": f"Bajo el cielo infinito camina la sombra número {idx}",
            "file_added_at": added,
            "last_played_at": played_at,
            "embedding": ev,
        })

    album_profiles = {
        ("aurora boreal", "vientos del sur"): {
            "artist_name": "Aurora Boreal",
            "album_name": "Vientos del Sur",
            "track_count": 3,
            "cohesion_score": 0.84,
            "concept_summary": "Travesía por la memoria",
            "narrative_arc": "Del duelo al amanecer",
            "emotional_progression": "Ascendente",
            "macro_theme_id": 1,
            "macro_theme_name": llm_svc.MACRO_THEME_BY_ID[1]["name"],
            "secondary_macro_theme_id": 2,
            "secondary_macro_theme_name": llm_svc.MACRO_THEME_BY_ID[2]["name"],
            "recurring_motifs": ["bruma", "horizonte"],
            "total_scrobbles": 53,
            "played_tracks_count": 2,
            "listen_coverage_pct": 80.0,
            "track_roles": [
                {"track_id": 1, "title": "Canción 1 Horizonte", "track_order": 1, "role_in_album": "Apertura", "user_play_count": 35},
                {"track_id": 2, "title": "Canción 2 Horizonte", "track_order": 2, "role_in_album": "Nudo", "user_play_count": 18},
                {"track_id": 3, "title": "Canción 3 Horizonte", "track_order": 3, "role_in_album": "Cierre", "user_play_count": 0},
            ],
        },
        ("neon ghosts", "city pulse"): {
            "artist_name": "Neon Ghosts",
            "album_name": "City Pulse",
            "track_count": 4,
            "cohesion_score": 0.79,
            "concept_summary": "Ciudad nocturna",
            "narrative_arc": "Circular",
            "emotional_progression": "Tensa",
            "macro_theme_id": 3,
            "macro_theme_name": llm_svc.MACRO_THEME_BY_ID[3]["name"],
            "secondary_macro_theme_id": 4,
            "secondary_macro_theme_name": llm_svc.MACRO_THEME_BY_ID[4]["name"],
            "recurring_motifs": ["neón", "lluvia"],
            "total_scrobbles": 48,
            "played_tracks_count": 3,
            "listen_coverage_pct": 75.0,
            "track_roles": [
                {"track_id": 7, "title": "Canción 7 Horizonte", "track_order": 1, "role_in_album": "Apertura", "user_play_count": 40},
                {"track_id": 8, "title": "Canción 8 Horizonte", "track_order": 2, "role_in_album": "Desvío", "user_play_count": 0},
                {"track_id": 9, "title": "Canción 9 Horizonte", "track_order": 3, "role_in_album": "Clímax", "user_play_count": 8},
            ],
        },
    }

    fake_bundle = {
        "corpus": corpus,
        "emb_matrix": np.vstack(e5_rows),
        "clap_matrix": np.vstack(clap_rows),
        "clap_valid_mask": np.ones(len(corpus), dtype=bool),
        "lyric_valid_mask": np.ones(len(corpus), dtype=bool),
        "album_profile_by_key": album_profiles,
        "lastfm_artist_neighbors": {
            "Aurora Boreal": [("Vortex Echo", 0.72), ("Neon Ghosts", 0.55)],
        },
        "lastfm_track_neighbors": {
            1: [(7, 0.65)],
        },
    }

    fams_global = llm_svc._build_initial_suggestion_families(
        bundle=fake_bundle,
        corpus=corpus,
        emb_matrix=fake_bundle["emb_matrix"],
        active_items=corpus,
    )
    assert len(fams_global) >= 20
    for _grp, fid, _kind, cands in fams_global:
        for q, _tags in cands:
            _assert_neutral(q, f"global:{fid}")

    fams_topic = llm_svc._build_initial_suggestion_families(
        bundle=fake_bundle,
        corpus=corpus,
        emb_matrix=fake_bundle["emb_matrix"],
        active_items=corpus[:6],
        topic_track_ids={1, 2, 3, 4, 5, 6},
        topic_info={"name": "Viaje Nocturno", "macro_theme_id": 1},
    )
    for _grp, fid, _kind, cands in fams_topic:
        for q, _tags in cands:
            _assert_neutral(q, f"topic:{fid}")

    # 3. Follow-ups deterministas
    followups = llm_svc._build_deterministic_followups(
        matched_tracks=corpus[:4],
        other_artist_albums=["Horizonte Nuevo"],
        other_similar_artists=["Neon Ghosts", "Solar Flare", "Vortex Echo"],
        primary_artist="Aurora Boreal",
        primary_album="Vientos del Sur",
        top_sub_topic="viaje",
        top_macro_name="Amor y Romance",
        other_macro_themes=["Nostalgia y Memoria"],
        years=[1998, 2018],
        lastfm_neighbors=["Vortex Echo"],
        top_subgenre="Progressive Rock",
        unrated_played_count=3,
    )
    assert len(followups) >= 5
    for fq in followups:
        _assert_neutral(fq, "deterministic_followup")


def test_fts_search_includes_unindexed_tracks_when_status_allows() -> None:
    """Verifica que la búsqueda por texto incluye pistas sin letra (not_found/pending) cuando el estado lo permite."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_fts_unindexed.db"
        init_db(db_path)

        album_name = "The Somnial Plunge into Cyclic Ebullition"
        artist_name = "Infant Annihilator"
        tracks_seed = [
            (1, "E:/Test/t1.flac", "Kumari Kandamned", artist_name, album_name),
            (2, "E:/Test/t2.flac", "Extispicy Suq", artist_name, album_name),
            (3, "E:/Test/t3.flac", "Paranatellon", artist_name, album_name),
            (4, "E:/Test/t4.flac", "Other Song", "Other Band", "Other Album"),
            (5, "F:/Test/t5.flac", "The Fall of Mahānīl", artist_name, album_name),
        ]
        with get_db_connection(db_path) as conn:
            for tid, fpath, title, artist, album in tracks_seed:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        user_play_count, user_rating,
                        status, preset_analyzed, preset_level,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, 'track.flac', 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, 'Metal', 2026,
                        0, 'C minor', 0,
                        10, 0.0,
                        'COMPLETED', 'NORMAL', 2,
                        '{}', '{}', '{}',
                        '2026-11-19T12:00:00Z', '2026-11-19T12:00:00Z'
                    );
                    """,
                    (tid, fpath, f"h_{tid}", title, artist, album),
                )
            conn.commit()

        # Pista 1: con letra encontrada y analizada (indexada en track_lyrics_fts)
        save_track_lyrics_atomic(
            track_id=1,
            lyrics_status="found",
            source="lyrics_ovh",
            language="en",
            is_synced=0,
            plain_lyrics="The path to power oft is paved with sin xylofonia.",
            db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=1,
            llm_model="test-fts",
            macro_theme_id=1,
            sub_topics=["Rituales demoníacos"],
            summary="Resumen de Kumari Kandamned",
            emotional_tone="Oscuro",
            lyric_valence=-0.5,
            poetic_density=0.7,
            key_quote="The path to power oft is paved with sin",
            embedding=compute_lyric_embedding("Resumen de Kumari Kandamned"),
            db_path=db_path,
        )

        # Pista 2 y 5: sin letra encontrada (not_found -> sin fila en track_lyrics_fts)
        save_track_lyrics_atomic(
            track_id=2,
            lyrics_status="not_found",
            source="",
            language="",
            is_synced=0,
            plain_lyrics="",
            db_path=db_path,
        )
        save_track_lyrics_atomic(
            track_id=5,
            lyrics_status="not_found",
            source="",
            language="",
            is_synced=0,
            plain_lyrics="",
            db_path=db_path,
        )
        # Pista 3: sin fila en track_lyrics (pending)

        res_all = search_lyrics_database_tracks(query=album_name, status=None, db_path=db_path)
        assert res_all["total"] == 4, f"Expected 4 tracks for status=None, got {res_all['total']}"
        assert {it["id"] for it in res_all["items"]} == {1, 2, 3, 5}

        # Match multi-token combinando artista + palabra del álbum
        res_multi = search_lyrics_database_tracks(
            query=f"{artist_name} Somnial", status=None, db_path=db_path
        )
        assert res_multi["total"] == 4, f"Expected 4 tracks for multi-token metadata query, got {res_multi['total']}"
        assert {it["id"] for it in res_multi["items"]} == {1, 2, 3, 5}

        # Match Unicode / macrones insensible a diacríticos sobre pista sin letra indexada
        for diacritic_q in ("Mahānīl", "Mahanil", "Fall Mahanil"):
            res_dia = search_lyrics_database_tracks(query=diacritic_q, status=None, db_path=db_path)
            assert [it["id"] for it in res_dia["items"]] == [5], f"Expected [5] for {diacritic_q}, got {res_dia['items']}"

        res_nf = search_lyrics_database_tracks(query=album_name, status="not_found", db_path=db_path)
        assert {it["id"] for it in res_nf["items"]} == {2, 5}

        res_pend = search_lyrics_database_tracks(query=album_name, status="pending", db_path=db_path)
        assert [it["id"] for it in res_pend["items"]] == [3]

        res_ana = search_lyrics_database_tracks(query=album_name, status="analyzed", db_path=db_path)
        assert [it["id"] for it in res_ana["items"]] == [1]

        res_lyric_only = search_lyrics_database_tracks(query="xylofonia", status=None, db_path=db_path)
        assert [it["id"] for it in res_lyric_only["items"]] == [1]


def test_sqlite_write_retry_and_503_handler() -> None:
    """Verifica reintentos de escritura ante 'database is locked', respuesta JSON 503 y escaneo secuencial RAG."""
    import main as backend_main
    from database import (
        _run_db_write_with_retry,
        fetch_all_analyzed_lyrics_for_rag,
        replace_clustered_lyric_topics,
        update_track_user_rating,
    )

    attempts = {"count": 0}

    def _flaky_write() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise sqlite3.OperationalError("database is locked")
        return "ok"

    res = _run_db_write_with_retry(_flaky_write, max_retries=4, base_delay=0.01)
    assert res == "ok"
    assert attempts["count"] == 3

    non_lock_attempts = {"count": 0}

    def _bad_sql() -> None:
        non_lock_attempts["count"] += 1
        raise sqlite3.OperationalError("no such table: missing_table")

    raised_non_lock = False
    try:
        _run_db_write_with_retry(_bad_sql, max_retries=4, base_delay=0.01)
    except sqlite3.OperationalError as exc:
        raised_non_lock = "no such table" in str(exc)
    assert raised_non_lock
    assert non_lock_attempts["count"] == 1

    orig_save_manual = backend_main.save_manual_track_lyrics
    try:
        def _raise_locked(**_kwargs):
            raise sqlite3.OperationalError("database is locked")

        backend_main.save_manual_track_lyrics = _raise_locked
        with TestClient(backend_main.app, raise_server_exceptions=False) as client:
            resp = client.put(
                "/api/tracks/1/lyrics",
                json={"lyrics_text": "Line one\nLine two\nLine three", "clean_genius_noise": True},
            )
            assert resp.status_code == 503, resp.text
            body = resp.json()
            assert "ocupada" in str(body.get("detail") or "").lower()
    finally:
        backend_main.save_manual_track_lyrics = orig_save_manual

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_rag_seq.db"
        init_db(db_path)
        clap_vec = np.ones(512, dtype=np.float32)
        emb_vec = np.ones(768, dtype=np.float32) * 0.5
        with get_db_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO tracks (
                    id, file_path, file_name, title, artist, album, genre, status,
                    deep_embedding_blob, updated_at
                ) VALUES
                    (1, 'C:/a.flac', 'a.flac', 'With Lyrics', 'Artist A', 'Album A', 'Metal', 'COMPLETED', ?, '2026-01-01T00:00:00Z'),
                    (2, 'C:/b.flac', 'b.flac', 'No Lyrics', 'Artist B', 'Album B', 'Rock', 'COMPLETED', NULL, '2026-01-01T00:00:00Z');
                """,
                (clap_vec.tobytes(),),
            )
            conn.commit()
        save_track_lyrics_atomic(
            track_id=1,
            lyrics_status="found",
            source="manual",
            language="en",
            plain_lyrics="Verse one\nVerse two",
            db_path=db_path,
        )
        save_track_lyrics_llm_atomic(
            track_id=1,
            llm_model="test-model",
            macro_theme_id=1,
            sub_topics=["Topic A"],
            summary="Summary text",
            emotional_tone="dark",
            lyric_valence=-0.4,
            poetic_density=0.7,
            embedding=emb_vec,
            db_path=db_path,
        )

        only_lyrics = fetch_all_analyzed_lyrics_for_rag(db_path=db_path, include_all_completed=False)
        assert len(only_lyrics) == 1
        assert only_lyrics[0]["id"] == 1
        assert only_lyrics[0]["macro_theme_id"] == 1
        assert bool(only_lyrics[0]["macro_theme_name"])
        assert bool(only_lyrics[0]["macro_theme_color"])
        assert only_lyrics[0]["embedding"] is not None and len(only_lyrics[0]["embedding"]) == 768
        assert only_lyrics[0]["clap_embedding"] is not None and len(only_lyrics[0]["clap_embedding"]) == 512

        all_completed = fetch_all_analyzed_lyrics_for_rag(db_path=db_path, include_all_completed=True)
        assert len(all_completed) == 2
        by_id = {item["id"]: item for item in all_completed}
        assert by_id[2]["lyrics_status"] == "pending"
        assert by_id[2]["macro_theme_name"] is None
        assert by_id[2]["macro_theme_color"] is None
        assert by_id[2]["summary"] == ""
        assert by_id[2]["embedding"] is None
        assert by_id[2]["clap_embedding"] is None

        # Verificar protección de escritura en assign_single_track_to_existing_topics, replace_clustered_lyric_topics y update_track_user_rating
        assert assign_single_track_to_existing_topics(1, 1, ["Topic A"], db_path=db_path) is False
        inserted = replace_clustered_lyric_topics(
            [
                {
                    "name": "Topic A",
                    "normalized_name": "topic a",
                    "macro_theme_id": 1,
                    "description": "Test cluster",
                    "keywords": ["Topic A"],
                    "track_assignments": [(1, 0.9)],
                }
            ],
            db_path=db_path,
        )
        assert inserted == 1
        assert assign_single_track_to_existing_topics(1, 1, ["Topic A"], db_path=db_path) is True

        rating_res = update_track_user_rating(1, 4.5, db_path=db_path)
        assert rating_res["user_rating"] == 4.5
        missing_raised = False
        try:
            update_track_user_rating(999999, 3.0, db_path=db_path)
        except KeyError:
            missing_raised = True
        assert missing_raised


def test_manual_lyrics_embed_in_audio_tags() -> None:
    import subprocess
    import soundfile as sf
    from mutagen.flac import FLAC
    from mutagen.mp3 import MP3

    from database import compute_partial_hash
    from services.lyrics_service import extract_local_lyrics, save_manual_track_lyrics

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "test_embed_manual.db"
        _seed_sample_tracks(db_path)

        # 1. Crear archivos reales FLAC, MP3 y WAV
        data = np.zeros(4410, dtype=np.float32)
        flac_path = tmp / "track_real.flac"
        sf.write(str(flac_path), data, 44100, format="FLAC")

        wav_path = tmp / "track_real.wav"
        sf.write(str(wav_path), data, 44100, format="WAV")

        mp3_path = tmp / "track_real.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(wav_path),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "128k",
                "-loglevel",
                "error",
                str(mp3_path),
            ],
            check=True,
        )

        flac_init_hash = compute_partial_hash(flac_path)
        mp3_init_hash = compute_partial_hash(mp3_path)

        with get_db_connection(db_path) as conn:
            conn.execute(
                "UPDATE tracks SET file_path = ?, file_size_bytes = ?, partial_hash = ? WHERE id = 1;",
                (str(flac_path), flac_path.stat().st_size, flac_init_hash),
            )
            conn.execute(
                "UPDATE tracks SET file_path = ?, file_size_bytes = ?, partial_hash = ?, format = 'MP3' WHERE id = 2;",
                (str(mp3_path), mp3_path.stat().st_size, mp3_init_hash),
            )
            conn.execute(
                "UPDATE tracks SET file_path = ?, file_size_bytes = ?, partial_hash = ?, format = 'WAV' WHERE id = 3;",
                (str(wav_path), wav_path.stat().st_size, compute_partial_hash(wav_path)),
            )
            conn.commit()

        # 2. Guardar LRC manual en FLAC con embed_in_file=True (default)
        lrc_es = (
            "[00:05.00]Caminando bajo la lluvia gris\n"
            "[00:10.00]Buscando luz en esta noche sin fin\n"
            "[00:15.00]Volviendo a empezar desde cero aquí\n"
        )
        res_flac = save_manual_track_lyrics(
            track_id=1,
            lyrics_text=lrc_es,
            embed_in_file=True,
            db_path=db_path,
        )
        assert res_flac["embedded_in_file"] is True
        assert res_flac["embed_warning"] == ""

        flac_tags = FLAC(str(flac_path))
        assert "Caminando bajo la lluvia gris" in flac_tags["LYRICS"][0]
        assert "[00:05.00]Caminando bajo la lluvia gris" in flac_tags["SYNCEDLYRICS"][0]

        extracted_flac = extract_local_lyrics(flac_path, title="Aurora", artist="Synth")
        assert extracted_flac["found"] is True
        assert extracted_flac["source"] == "embedded_tag"
        assert extracted_flac["is_synced"] == 1

        with get_db_connection(db_path) as conn:
            row1 = conn.execute("SELECT file_size_bytes, partial_hash FROM tracks WHERE id = 1;").fetchone()
            assert int(row1["file_size_bytes"]) == flac_path.stat().st_size
            assert row1["partial_hash"] == compute_partial_hash(flac_path)
            assert row1["partial_hash"] != flac_init_hash

        # 3. Guardar letra plana en MP3 con embed_in_file=True
        plain_en = "Neon lights shining across the midnight highway\nRunning faster until dawn breaks"
        res_mp3 = save_manual_track_lyrics(
            track_id=2,
            lyrics_text=plain_en,
            language="en",
            embed_in_file=True,
            db_path=db_path,
        )
        assert res_mp3["embedded_in_file"] is True
        assert res_mp3["embed_warning"] == ""

        mp3_tags = MP3(str(mp3_path)).tags
        assert mp3_tags is not None
        uslt_frames = mp3_tags.getall("USLT")
        assert len(uslt_frames) == 1
        assert uslt_frames[0].lang == "eng"
        assert "Neon lights shining" in uslt_frames[0].text

        extracted_mp3 = extract_local_lyrics(mp3_path, title="Highway", artist="Synth")
        assert extracted_mp3["found"] is True
        assert extracted_mp3["source"] == "embedded_tag"

        with get_db_connection(db_path) as conn:
            row2 = conn.execute("SELECT file_size_bytes, partial_hash FROM tracks WHERE id = 2;").fetchone()
            assert int(row2["file_size_bytes"]) == mp3_path.stat().st_size
            assert row2["partial_hash"] == compute_partial_hash(mp3_path)

        # 4. Con embed_in_file=False NO debe tocar el archivo
        hash_before_no_embed = compute_partial_hash(mp3_path)
        res_no_embed = save_manual_track_lyrics(
            track_id=2,
            lyrics_text="Different text only stored in sqlite database\nSecond line only in sqlite",
            embed_in_file=False,
            db_path=db_path,
        )
        assert res_no_embed["embedded_in_file"] is False
        assert res_no_embed["embed_warning"] == ""
        assert compute_partial_hash(mp3_path) == hash_before_no_embed
        assert "Neon lights shining" in MP3(str(mp3_path)).tags.getall("USLT")[0].text

        # 5. Con WAV (o archivo ausente) guarda en BD y devuelve aviso claro sin lanzar excepción
        res_wav = save_manual_track_lyrics(
            track_id=3,
            lyrics_text="Letras guardadas para un archivo wav sin soporte de tags\nSegunda línea",
            embed_in_file=True,
            db_path=db_path,
        )
        assert res_wav["found"] is True
        assert res_wav["embedded_in_file"] is False
        assert "WAV" in res_wav["embed_warning"]

        missing_path = tmp / "missing_file.flac"
        with get_db_connection(db_path) as conn:
            conn.execute("UPDATE tracks SET file_path = ? WHERE id = 3;", (str(missing_path),))
            conn.commit()
        res_missing = save_manual_track_lyrics(
            track_id=3,
            lyrics_text="Letras guardadas aunque el NAS no esté accesible en este momento",
            embed_in_file=True,
            db_path=db_path,
        )
        assert res_missing["found"] is True
        assert res_missing["embedded_in_file"] is False
        assert "no se encontró" in res_missing["embed_warning"].lower()


def test_followup_open_start_rejects_anaphora_and_uses_starters() -> None:
    """Verifica que en turnos de apertura sin contexto musical se rechazan anáforas y se proponen starters autocontenidos."""
    # 1. Detector de referencias anafóricas
    assert llm_svc._has_anaphoric_reference("¿Cómo aborda Fear Factory un tema similar desde otro ángulo?")
    assert llm_svc._has_anaphoric_reference("¿Qué enfoque lírico aporta Soundgarden frente a estas canciones?")
    assert llm_svc._has_anaphoric_reference("¿Hay canciones con esta misma temática pero con ritmo rápido (>120 BPM)?")
    assert llm_svc._has_anaphoric_reference("¿Qué canciones de esta etapa superan los 120 BPM?")
    assert not llm_svc._has_anaphoric_reference("¿Qué temas dominan en las letras de Fear Factory dentro de la biblioteca?")
    assert not llm_svc._has_anaphoric_reference('¿Qué canciones destacan dentro del macro-tema "Desamor y Duelo" en la biblioteca?')

    # 2. Generador determinista de apertura (sin anáforas y con tono neutro/impersonal)
    personal_re = re.compile(
        r"\b(tú|tu|tus|tienes|escuchabas|has|añadiste|incorporaste|sumaste|acumulas|"
        r"tuvieras|prefieres|repites|quiero|mi|mis|te|me)\b|"
        r"muéstrame|recomiéndame|llévame|analízame",
        flags=re.IGNORECASE,
    )
    starters = llm_svc._build_deterministic_followups(
        matched_tracks=[],
        other_artist_albums=[],
        other_similar_artists=["Fear Factory", "Opeth", "Katatonia"],
        primary_artist="",
        primary_album="",
        top_sub_topic="",
        top_macro_name="",
        other_macro_themes=["Introspección y Existencia", "Desamor y Duelo"],
        is_open_start=True,
    )
    assert len(starters) >= 5, starters
    for q in starters:
        assert not llm_svc._has_anaphoric_reference(q), f"Anáfora inesperada en starter: {q!r}"
        assert not personal_re.search(q), f"Tono personal inesperado en starter: {q!r}"

    # 3. Flujo completo de generate_lyrics_followup_questions ante un saludo ("HOLA")
    corpus = [
        {
            "id": 1,
            "artist": "Fear Factory",
            "album": "Demanufacture",
            "title": "Replica",
            "year": 1995,
            "bpm": 132.0,
            "macro_theme_id": 7,
            "macro_theme_name": "Introspección y Existencia",
            "sub_topics": ["deshumanización", "tecnología"],
        },
        {
            "id": 2,
            "artist": "Opeth",
            "album": "Blackwater Park",
            "title": "The Drapery Falls",
            "year": 2001,
            "bpm": 116.0,
            "macro_theme_id": 2,
            "macro_theme_name": "Desamor y Duelo",
            "sub_topics": ["melancolía"],
        },
        {
            "id": 3,
            "artist": "Katatonia",
            "album": "The Great Cold Distance",
            "title": "My Twin",
            "year": 2006,
            "bpm": 124.0,
            "macro_theme_id": 2,
            "macro_theme_name": "Desamor y Duelo",
            "sub_topics": ["soledad"],
        },
    ]
    fake_bundle = {
        "corpus": corpus,
        "artist_catalog": llm_svc._build_field_catalog(
            corpus,
            field="artist",
            norm_field="_artist_norm",
            merge_leading_article=True,
        ),
    }

    orig_get_bundle = llm_svc._get_rag_bundle
    orig_resolve = llm_svc._resolve_backend_and_model_with_url
    orig_ollama_chat = llm_svc._call_ollama_chat
    captured_system_prompts: list[str] = []
    try:
        llm_svc._get_rag_bundle = lambda db_path=None: fake_bundle
        llm_svc._resolve_backend_and_model_with_url = lambda *a, **kw: ("ollama", "qwen/qwen3.5-9b", "http://127.0.0.1:1234/v1")

        def _mock_greeting_followups(messages, *args, **kwargs):
            captured_system_prompts.append(messages[0]["content"])
            return json.dumps({
                "questions": [
                    "¿Cómo aborda Fear Factory un tema similar desde otro ángulo?",
                    "¿Qué canciones de esta etapa superan los 120 BPM?",
                    "¿Qué temas dominan en las letras de Fear Factory dentro de la biblioteca?",
                    '¿Qué canciones destacan dentro del macro-tema "Desamor y Duelo" en la colección?',
                ]
            })

        llm_svc._call_ollama_chat = _mock_greeting_followups

        res = llm_svc.generate_lyrics_followup_questions(
            query="HOLA",
            answer="¡Hola! Soy tu musicólogo agéntico e investigador de biblioteca...",
            matched_tracks=[],
            previous_questions=["HOLA"],
        )
        qs = res["questions"]
        assert len(qs) == 2, qs
        assert all(not llm_svc._has_anaphoric_reference(q) for q in qs), qs
        assert any("Fear Factory" in q for q in qs), qs
        assert any("Desamor y Duelo" in q for q in qs), qs
        assert captured_system_prompts, "No se capturó el system prompt"
        assert "autocontenidas" in captured_system_prompts[-1]
        assert "temática similar desde otro ángulo?'" not in captured_system_prompts[-1]
    finally:
        llm_svc._get_rag_bundle = orig_get_bundle
        llm_svc._resolve_backend_and_model_with_url = orig_resolve
        llm_svc._call_ollama_chat = orig_ollama_chat


def test_album_reprocess_tracks_queue() -> None:
    """Verifica encolado FIFO secuencial de canciones de álbum (incluyendo encadenado en vivo)."""
    import threading
    import time

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_album_queue.db"
        init_db(db_path)

        with get_db_connection(db_path) as conn:
            sample_rows = [
                # Album 1: track 20 tiene más plays que track 10, pero el orden pedido es [10, 20, 30, 40]
                (10, "Artist A", "Song One", "Album One", 10, "First song lyrics line\nSecond line of track one"),
                (20, "Artist A", "Song Two", "Album One", 999, "Second song lyrics line\nAnother verse here"),
                (30, "Artist A", "Song Three", "Album One", 5, "Third song lyrics line\nClosing chorus here"),
                (40, "Artist A", "Instrumental Interlude", "Album One", 2, ""),
                # Album 2: track 50 comparte letra idéntica con track 10 para verificar force sin cache intra-cola
                (50, "Artist B", "Other One", "Album Two", 1, "First song lyrics line\nSecond line of track one"),
                (60, "Artist B", "Other Two", "Album Two", 50, "Fifth track lyrics line\nFinal words in album two"),
            ]
            for tid, artist, title, album, plays, lyrics in sample_rows:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                        format, title, artist, album, genre, year,
                        is_instrumental, musical_key, is_live,
                        status, preset_analyzed, preset_level, user_play_count,
                        scalar_metrics_json, stats_metrics_json, external_metadata_json,
                        analyzed_at, updated_at
                    ) VALUES (
                        ?, ?, ?, 'E:/Test', 1024, ?,
                        'FLAC', ?, ?, ?, 'Rock', 2024,
                        0, 'C major', 0,
                        'COMPLETED', 'NORMAL', 2, ?,
                        '{}', '{}', '{}',
                        '2026-12-01T10:00:00Z', '2026-12-01T10:00:00Z'
                    );
                    """,
                    (tid, f"E:/Test/t{tid}.flac", f"t{tid}.flac", f"hq_{tid}", title, artist, album, plays),
                )
            conn.commit()

        for tid, _artist, _title, _album, _plays, lyrics in sample_rows:
            if lyrics:
                save_track_lyrics_atomic(
                    track_id=tid,
                    lyrics_status="found",
                    source="local_txt",
                    language="en",
                    is_synced=0,
                    plain_lyrics=lyrics,
                    db_path=db_path,
                )

        orch = LyricsLLMOrchestrator(db_path=db_path)
        orig_resolve = llm_svc._resolve_backend_and_model_with_url
        orig_ollama_chat = llm_svc._call_ollama_chat
        orig_emb = llm_svc.compute_lyric_embedding
        orig_stanza_emb = llm_svc.compute_lyric_stanza_embeddings

        processed_titles: list[str] = []
        first_entered = threading.Event()
        release_first = threading.Event()

        def _fake_resolve(backend: str = "auto", model_name: str | None = None):
            return ("ollama", model_name or "qwen/qwen4-35b-a3b", "http://127.0.0.1:1234")

        def _fake_ollama_chat(messages, *args, **kwargs):
            user_msg = "\n".join(str(m.get("content") or "") for m in messages)
            m_title = re.search(r'Canción:\s*"([^"]+)"', user_msg)
            title_val = m_title.group(1).strip() if m_title else "unknown"
            processed_titles.append(title_val)
            if len(processed_titles) == 1:
                first_entered.set()
                assert release_first.wait(timeout=5.0), "Timeout esperando desbloqueo de test"
            return json.dumps(
                {
                    "macro_theme_id": 1,
                    "sub_topics": ["Identidad"],
                    "summary": f"Resumen de {title_val}",
                    "emotional_tone": "Introspectivo",
                    "lyric_valence": 0.1,
                    "poetic_density": 0.6,
                    "key_quote": f"Quote from {title_val}",
                }
            )

        fake_vec = np.ones(768, dtype=np.float32) / np.sqrt(768.0)

        try:
            llm_svc._resolve_backend_and_model_with_url = _fake_resolve
            llm_svc._call_ollama_chat = _fake_ollama_chat
            llm_svc.compute_lyric_embedding = lambda *args, **kwargs: fake_vec
            llm_svc.compute_lyric_stanza_embeddings = lambda *args, **kwargs: ([], np.zeros((0, 768), dtype=np.float32))

            res1 = orch.enqueue_tracks(
                track_ids=[10, 20, 30, 40],
                backend="auto",
                source_label="«Album One»",
            )
            assert res1["queued_count"] == 3, res1
            assert res1["skipped_no_lyrics"] == 1, res1
            assert res1["appended_to_running"] is False, res1

            assert first_entered.wait(timeout=5.0), "La primera pista no arrancó a tiempo"

            # Encolar Album Two mientras Album One está corriendo
            res2 = orch.enqueue_tracks(
                track_ids=[50, 60],
                backend="auto",
                source_label="«Album Two»",
            )
            assert res2["queued_count"] == 2, res2
            assert res2["appended_to_running"] is True, res2
            assert res2["status"]["total"] == 5, res2["status"]
            assert res2["status"]["queued_tracks"] == 2, res2["status"]

            # Re-encolar el mismo Album Two no debe duplicar pendientes
            res2_dup = orch.enqueue_tracks(
                track_ids=[50, 60],
                backend="auto",
                source_label="«Album Two»",
            )
            assert res2_dup["queued_count"] == 0, res2_dup
            assert res2_dup["already_queued_count"] == 2, res2_dup

            release_first.set()

            deadline = time.time() + 10.0
            while orch.get_status()["is_running"] and time.time() < deadline:
                time.sleep(0.05)

            final_st = orch.get_status()
            assert final_st["is_running"] is False, final_st
            assert final_st["phase"] == "completed", final_st
            assert final_st["processed"] == 5, final_st
            assert final_st["analyzed"] == 5, final_st
            assert final_st["queued_tracks"] == 0, final_st
            assert processed_titles == [
                "Song One",
                "Song Two",
                "Song Three",
                "Other One",
                "Other Two",
            ], f"Orden inesperado: {processed_titles}"

            # Verificar endpoint FastAPI /api/lyrics/albums/{album_id}/reprocess-tracks?reanalyze_album=true
            orig_get_album = backend_main.get_lyric_album_by_id
            orig_orch = backend_main.lyrics_llm_orchestrator
            orig_read_tel = backend_main.read_telemetry
            orig_analyze_single_album = llm_svc.AlbumLyricsLLMOrchestrator.analyze_single_album
            album_calls: list[int] = []
            try:
                processed_titles.clear()

                def _fake_analyze_single_album(self_alb, aid: int, backend: str = "auto", model_name=None):
                    assert processed_titles == ["Other One", "Other Two"], (
                        f"El álbum debe analizarse tras las canciones, pero iban: {processed_titles}"
                    )
                    album_calls.append(int(aid))
                    return {"id": int(aid)}

                llm_svc.AlbumLyricsLLMOrchestrator.analyze_single_album = _fake_analyze_single_album
                backend_main.lyrics_llm_orchestrator = orch
                backend_main.read_telemetry = lambda *a, **kw: None
                backend_main.get_lyric_album_by_id = lambda aid: (
                    {
                        "id": 77,
                        "album_name": "Album Two",
                        "artist_name": "Artist B",
                        "tracks": [{"track_id": 50}, {"track_id": 60}],
                    }
                    if aid == 77
                    else None
                )
                client = TestClient(backend_main.app)
                resp = client.post("/api/lyrics/albums/77/reprocess-tracks?backend=auto&reanalyze_album=true")
                assert resp.status_code == 200, resp.text
                payload = resp.json()
                assert payload["album_id"] == 77
                assert payload["queued_count"] == 2
                assert payload["reanalyze_album"] is True
                deadline2 = time.time() + 10.0
                while orch.get_status()["is_running"] and time.time() < deadline2:
                    time.sleep(0.05)
                assert processed_titles == ["Other One", "Other Two"], processed_titles
                assert album_calls == [77], album_calls
            finally:
                llm_svc.AlbumLyricsLLMOrchestrator.analyze_single_album = orig_analyze_single_album
                backend_main.get_lyric_album_by_id = orig_get_album
                backend_main.lyrics_llm_orchestrator = orig_orch
                backend_main.read_telemetry = orig_read_tel
        finally:
            release_first.set()
            llm_svc._resolve_backend_and_model_with_url = orig_resolve
            llm_svc._call_ollama_chat = orig_ollama_chat
            llm_svc.compute_lyric_embedding = orig_emb
            llm_svc.compute_lyric_stanza_embeddings = orig_stanza_emb


if __name__ == "__main__":
    import database as _db_mod
    import services.lyrics_llm_service as _llm_svc
    import services.lyrics_service as _lyr_svc
    with tempfile.TemporaryDirectory() as _global_tmp:
        _sandbox_db = Path(_global_tmp) / "global_sandbox.db"
        init_db(_sandbox_db)
        _orig_db_path = _db_mod.DB_PATH
        _orig_llm_db = _llm_svc.DB_PATH
        _orig_lyr_db = _lyr_svc.DB_PATH
        _db_mod.DB_PATH = _sandbox_db
        _llm_svc.DB_PATH = _sandbox_db
        _lyr_svc.DB_PATH = _sandbox_db
        try:
            test_end_to_end_lyrics_pipeline()
            test_capture_single_track_and_fastapi_routes()
            test_lyrics_optimizations()
            test_ollama_vram_unload_on_finish()
            test_rag_artist_detection_and_profiling()
            test_qwen_context_and_metrics_toggle()
            test_multihop_rag_chatbot_flows()
            test_dynamic_chat_suggestions_variety()
            test_album_holistic_analysis_option2()
            test_rag_genre_filtering_coherence_and_poetic_ranking()
            test_adaptive_rag_context_and_homonymous_albums()
            test_rag_listening_profile_multihop_and_steps()
            test_album_timing_predictor_global_normalization()
            test_acoustic_intensity_dynamic_remaster_and_camelot_mode()
            test_album_fetch_no_upfront_disk_io_and_lazy_tag_order()
            test_lyrics_database_and_albums_sorting()
            test_dynamic_suggestions_and_acoustic_intents()
            test_rag_artist_leading_article_unification()
            test_neural_rag_clap_and_reranker()
            test_topic_clustering_refinement_and_macro_rebalance()
            test_multivector_stanza_maxsim_rag()
            test_followup_anti_repetition_and_entity_saturation()
            test_file_added_at_sync_agent_and_suggestions()
            test_qwen35_tool_call_xml_and_last_turn_guard()
            test_poetic_density_filter_and_agent_safeguards()
            test_homonymous_artist_album_disambiguation()
            test_chat_subtopic_scope_filtering()
            test_parse_lrc_to_plain_and_lrclib_strips_timestamps()
            test_lyrics_summary_matches_llm_candidate_filters()
            test_genre_taxonomy_integration_in_lyrics_and_rag()
            test_extended_chat_templates_and_agent_signals()
            test_genius_lookup_and_manual_lyrics_editor()
            test_sqlite_write_retry_and_503_handler()
            test_neutral_impersonal_chat_suggestion_templates()
            test_fts_search_includes_unindexed_tracks_when_status_allows()
            test_manual_lyrics_embed_in_audio_tags()
            test_followup_open_start_rejects_anaphora_and_uses_starters()
            test_album_reprocess_tracks_queue()
        finally:
            _db_mod.DB_PATH = _orig_db_path
            _llm_svc.DB_PATH = _orig_llm_db
            _lyr_svc.DB_PATH = _orig_lyr_db
    print("OK: all lyrics tests (including neural RAG, tool-calling agent & CLAP centered) passed!")
