"""Tests de integración y regresión para LM Studio Client, Taxonomía de Géneros (2 niveles) y Asesor de Descubrimiento."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import (
    clear_genre_taxonomy,
    fetch_albums_for_genre_taxonomy,
    fetch_genre_taxonomy_overlay_map,
    get_db_connection,
    get_genre_taxonomy_overlay_signature,
    get_genre_taxonomy_summary,
    init_db,
    save_album_genre_taxonomy_atomic,
)
import services.chatbot_agent as chatbot_svc
import services.discover_advisor_service as advisor_svc
import services.genre_taxonomy_service as tax_svc
import services.lmstudio_client as lms_client
import services.lyrics_llm_service as llm_svc


def _seed_sample_db(db_path: Path) -> None:
    init_db(db_path)
    now_iso = "2026-11-25T01:00:00+00:00"
    with get_db_connection(db_path) as conn:
        tracks = [
            (
                "E:/Music/Tool/Lateralus/01 - The Grudge.flac",
                "01 - The Grudge.flac",
                "E:/Music",
                "The Grudge",
                "Tool",
                "Lateralus",
                "Prog Metal; Seen Live; Rock",
                2001,
                "FLAC",
                "COMPLETED",
                "DEEP",
                3,
                json.dumps({"bpm": 124.0, "lufs_integrated_approx": -11.2, "dynamic_range_db": 9.8, "harmonic_ratio": 0.48}),
                12,
                5.0,
                3,
                "5A",
                "C min",
                now_iso,
                now_iso,
            ),
            (
                "E:/Music/Tool/Lateralus/02 - Schism.flac",
                "02 - Schism.flac",
                "E:/Music",
                "Schism",
                "Tool",
                "Lateralus",
                "Progressive Metal / Alternative",
                2001,
                "FLAC",
                "COMPLETED",
                "DEEP",
                3,
                json.dumps({"bpm": 108.0, "lufs_integrated_approx": -10.5, "dynamic_range_db": 10.1, "harmonic_ratio": 0.51}),
                0,
                0.0,
                0,
                "10B",
                "D maj",
                now_iso,
                now_iso,
            ),
            (
                "E:/Music/Carbon Based Lifeforms/Hydroponic Garden/01 - Central Plains.flac",
                "01 - Central Plains.flac",
                "E:/Music",
                "Central Plains",
                "Carbon Based Lifeforms",
                "Hydroponic Garden",
                "Psybient; Ambient Electronic",
                2003,
                "FLAC",
                "COMPLETED",
                "DEEP",
                3,
                json.dumps({"bpm": 92.0, "lufs_integrated_approx": -14.8, "dynamic_range_db": 13.4, "harmonic_ratio": 0.82}),
                0,
                0.0,
                0,
                "8A",
                "A min",
                now_iso,
                now_iso,
            ),
        ]
        for row in tracks:
            conn.execute(
                """
                INSERT INTO tracks (
                    file_path, file_name, folder_root, title, artist, album, genre, year,
                    format, status, preset_analyzed, preset_level, scalar_metrics_json,
                    user_play_count, user_rating, plex_view_count, camelot_code, musical_key,
                    analyzed_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                row,
            )
        conn.execute(
            """
            INSERT INTO user_scrobbles (artist, track_title, album, timestamp_epoch, timestamp_iso, created_at)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            ("Tool", "The Grudge", "Lateralus", int(time.time()) - 3600, now_iso, now_iso),
        )
        conn.commit()


def test_lmstudio_client_parsing_and_fallback() -> None:
    raw = "<think>razonamiento interno</think>\n```json\n{\"macro_genre_id\": 1, \"ok\": true}\n```"
    assert lms_client.strip_thinking_tags(raw).startswith("```json")
    parsed = lms_client.extract_json_dict(raw)
    assert parsed == {"macro_genre_id": 1, "ok": True}

    calls = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict:
            return self._payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _FakeClient:
        def post(self, url: str, json: dict):
            calls.append((url, dict(json)))
            if "reasoning_effort" in json or "response_format" in json:
                return _FakeResp(400, {"error": "unsupported"})
            return _FakeResp(
                200,
                {
                    "model": "qwen/qwen3.5-9b",
                    "choices": [
                        {
                            "message": {"content": "<think>ok</think>{\"hello\": \"world\"}"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

    res = lms_client.call_lmstudio_chat(
        [{"role": "user", "content": "hi"}],
        base_url="http://127.0.0.1:1234/v1",
        model_name="qwen/qwen3.5-9b",
        json_schema={"type": "object", "properties": {"hello": {"type": "string"}}},
        client=_FakeClient(),  # type: ignore[arg-type]
    )
    assert len(calls) == 3  # 1st full -> 2nd without reasoning_effort -> 3rd without response_format
    assert lms_client.extract_json_dict(res["content"]) == {"hello": "world"}


def test_genre_taxonomy_db_and_orchestrator() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_tax.db"
        _seed_sample_db(db_path)

        pending = fetch_albums_for_genre_taxonomy(db_path=db_path)
        assert len(pending) == 2
        sig_before = get_genre_taxonomy_overlay_signature(db_path=db_path)
        assert sig_before[1] == 0

        orig_resolve = tax_svc.resolve_lmstudio_runtime
        orig_chat = tax_svc.call_lmstudio_chat
        try:
            tax_svc.resolve_lmstudio_runtime = lambda **kw: {
                "reachable": True,
                "base_url": "http://127.0.0.1:1234/v1",
                "model": "qwen/qwen3.5-9b",
                "models": ["qwen/qwen3.5-9b"],
                "error": None,
            }

            def _fake_chat(messages, **kw):
                user_txt = messages[-1]["content"]
                if "Lateralus" in user_txt:
                    body = {
                        "macro_genre_id": 1,
                        "macro_genre": "Metal",
                        "clean_subgenres": ["Progressive Metal", "Alternative Metal", "Seen Live"],
                        "confidence": 0.96,
                        "rationale": "Metal progresivo complejo con métricas irregulares.",
                    }
                else:
                    body = {
                        "macro_genre_id": 4,
                        "macro_genre": "Electrónica",
                        "clean_subgenres": ["Psybient", "Ambient Electronic"],
                        "confidence": 0.92,
                        "rationale": "Electrónica ambiental psicodélica.",
                    }
                return {"content": json.dumps(body), "finish_reason": "stop", "model": "qwen/qwen3.5-9b", "latency_ms": 15.0}

            tax_svc.call_lmstudio_chat = _fake_chat

            orch = tax_svc.GenreTaxonomyOrchestrator(db_path=db_path)
            orch.start(concurrency=1)
            for _ in range(80):
                st = orch.get_status(include_summary=False)
                if not st["is_running"]:
                    break
                time.sleep(0.05)

            st_final = orch.get_status(include_summary=True)
            assert st_final["state"] == "COMPLETED"
            assert st_final["processed_albums"] == 2
            assert st_final["classified_tracks"] == 3
            assert st_final["failed_albums"] == 0

            # Verificar que tracks.genre original NO fue sobrescrito
            with get_db_connection(db_path) as conn:
                row_tool = conn.execute(
                    "SELECT genre, macro_genre_id, macro_genre, clean_subgenres_json FROM tracks WHERE title = 'The Grudge';"
                ).fetchone()
                assert row_tool["genre"] == "Prog Metal; Seen Live; Rock"
                assert row_tool["macro_genre_id"] == 1
                assert row_tool["macro_genre"] == "Metal"
                subs = json.loads(row_tool["clean_subgenres_json"])
                assert "Progressive Metal" in subs
                assert "Seen Live" not in subs  # filtrado por basura genérica

            summary = get_genre_taxonomy_summary(db_path=db_path)
            assert summary["classified_albums"] == 2
            assert summary["classified_tracks"] == 3
            assert summary["pending_albums"] == 0

            ov_map = fetch_genre_taxonomy_overlay_map(db_path=db_path)
            assert len(ov_map) == 3
            sig_after = get_genre_taxonomy_overlay_signature(db_path=db_path)
            assert sig_after[0] == 2 and sig_after[1] == 3

            cleared = clear_genre_taxonomy(db_path=db_path)
            assert cleared["classified_albums"] == 0
            assert cleared["classified_tracks"] == 0
            with get_db_connection(db_path) as conn:
                raw_g = conn.execute("SELECT genre FROM tracks WHERE title = 'The Grudge';").fetchone()[0]
                assert raw_g == "Prog Metal; Seen Live; Rock"
        finally:
            tax_svc.resolve_lmstudio_runtime = orig_resolve
            tax_svc.call_lmstudio_chat = orig_chat


def test_discover_advisor_on_demand_and_cache() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_advisor.db"
        _seed_sample_db(db_path)
        save_album_genre_taxonomy_atomic(
            album_group_key="carbon based lifeforms::hydroponic garden",
            artist="Carbon Based Lifeforms",
            album="Hydroponic Garden",
            track_ids=[3],
            raw_genres=["Psybient"],
            macro_genre_id=4,
            macro_genre="Electrónica",
            clean_subgenres=["Psybient", "Ambient Electronic"],
            db_path=db_path,
        )

        orig_resolve = advisor_svc.resolve_lmstudio_runtime
        orig_chat = advisor_svc.call_lmstudio_chat
        chat_calls = {"count": 0}
        try:
            # 1) Offline error handling
            advisor_svc.resolve_lmstudio_runtime = lambda **kw: {
                "reachable": False,
                "base_url": "http://127.0.0.1:1234/v1",
                "model": "",
                "models": [],
                "error": "LM Studio apagado",
            }
            try:
                advisor_svc.explain_recommendation_item(
                    {"entity_key": "track::cbl::cp", "scope": "local", "entity_type": "track", "artist": "Carbon Based Lifeforms", "title": "Central Plains", "track_ids": [3]},
                    db_path=db_path,
                )
                raise AssertionError("Debió fallar cuando LM Studio está offline")
            except RuntimeError as exc:
                assert "LM Studio" in str(exc)

            # 2) Explain + cache + force_refresh
            advisor_svc.resolve_lmstudio_runtime = lambda **kw: {
                "reachable": True,
                "base_url": "http://127.0.0.1:1234/v1",
                "model": "qwen/qwen3.5-9b",
                "models": ["qwen/qwen3.5-9b"],
                "error": None,
            }

            def _fake_advisor_chat(messages, **kw):
                chat_calls["count"] += 1
                sys_p = messages[0]["content"]
                if "Briefing de Redescubrimiento" in sys_p:
                    return {
                        "content": json.dumps(
                            {
                                "title": "Tu radar de hoy: Metal técnico y texturas espaciales",
                                "taste_pulse": "Vienes de Tool con 5★ en Plex y te encaja explorar paisajes dinámicos.",
                                "top_picks": [
                                    {"entity_key": "track::tool::schism", "label": "Tool — Schism", "pitch": "Riff hermano de The Grudge aún sin oír."},
                                    {"entity_key": "invented::fake", "label": "Fake", "pitch": "Debe filtrarse."},
                                ],
                                "forgotten_spotlight": {
                                    "entity_key": "album::cbl::hg",
                                    "label": "Carbon Based Lifeforms — Hydroponic Garden",
                                    "pitch": "Disco al 0% con gran rango dinámico ideal para cambiar de registro.",
                                },
                            }
                        ),
                        "finish_reason": "stop",
                        "model": "qwen/qwen3.5-9b",
                        "latency_ms": 42.0,
                    }
                return {
                    "content": json.dumps(
                        {
                            "headline": "Puente directo con tus 5★ en Tool",
                            "explanation": "Aunque pertenece a Electrónica (Psybient), comparte riqueza atmosférica y rango dinámico de 13.4 dB.",
                            "listening_tip": "Empieza por Central Plains con auriculares.",
                            "connection_points": ["5★ Tool", "13.4 dB DR", "0 escuchas"],
                        }
                    ),
                    "finish_reason": "stop",
                    "model": "qwen/qwen3.5-9b",
                    "latency_ms": 28.5,
                }

            advisor_svc.call_lmstudio_chat = _fake_advisor_chat

            req_item = {
                "entity_key": "track::cbl::central_plains",
                "scope": "local",
                "entity_type": "track",
                "badge_kind": "forgotten_gem",
                "artist": "Carbon Based Lifeforms",
                "title": "Central Plains",
                "album": "Hydroponic Garden",
                "track_ids": [3],
                "representative_track_id": 3,
                "seed_window": "180d",
            }
            r1 = advisor_svc.explain_recommendation_item(req_item, db_path=db_path)
            assert r1["cached"] is False
            assert "5★" in r1["headline"]
            assert chat_calls["count"] == 1

            r2 = advisor_svc.explain_recommendation_item(req_item, db_path=db_path)
            assert r2["cached"] is True
            assert chat_calls["count"] == 1

            r3 = advisor_svc.explain_recommendation_item({**req_item, "force_refresh": True}, db_path=db_path)
            assert r3["cached"] is False
            assert chat_calls["count"] == 2

            br = advisor_svc.generate_rediscovery_briefing(
                {
                    "scope": "local",
                    "category": "all",
                    "seed_window": "180d",
                    "items": [
                        {"entity_key": "track::tool::schism", "entity_type": "track", "artist": "Tool", "title": "Schism", "score": 95.0},
                        {"entity_key": "album::cbl::hg", "entity_type": "album", "badge_kind": "forgotten_gem", "artist": "Carbon Based Lifeforms", "album": "Hydroponic Garden", "score": 88.0},
                    ],
                },
                db_path=db_path,
            )
            assert len(br["top_picks"]) == 1  # 'invented::fake' filtrado
            assert br["top_picks"][0]["entity_key"] == "track::tool::schism"
            assert br["forgotten_spotlight"] is not None
            assert br["forgotten_spotlight"]["entity_key"] == "album::cbl::hg"
        finally:
            advisor_svc.resolve_lmstudio_runtime = orig_resolve
            advisor_svc.call_lmstudio_chat = orig_chat


def test_lmstudio_client_retries_transient_500_and_surfaces_error_detail() -> None:
    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict:
            return self._payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    # Caso A: 500 transitorio x2 y luego 200 OK
    attempts_ok = {"count": 0}

    class _TransientThenOkClient:
        def post(self, url: str, json: dict):
            attempts_ok["count"] += 1
            if attempts_ok["count"] <= 2:
                return _FakeResp(500, {"error": {"message": "Model does not exist"}})
            return _FakeResp(
                200,
                {
                    "model": "qwen/qwen3.5-9b",
                    "choices": [
                        {
                            "message": {"content": "{\"ok\": true}"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

    res = lms_client.call_lmstudio_chat(
        [{"role": "user", "content": "hi"}],
        base_url="http://127.0.0.1:1234/v1",
        model_name="qwen/qwen3.5-9b",
        max_retries=2,
        retry_backoff_sec=0.0,
        client=_TransientThenOkClient(),  # type: ignore[arg-type]
    )
    assert attempts_ok["count"] == 3
    assert lms_client.extract_json_dict(res["content"]) == {"ok": True}

    # Caso B: 500 persistente expone HTTP 500 y detalle real del servidor
    attempts_fail = {"count": 0}

    class _Always500Client:
        def post(self, url: str, json: dict):
            attempts_fail["count"] += 1
            return _FakeResp(500, {"error": {"message": "Model does not exist"}})

    try:
        lms_client.call_lmstudio_chat(
            [{"role": "user", "content": "hi"}],
            base_url="http://127.0.0.1:1234/v1",
            model_name="qwen/qwen3.5-9b",
            max_retries=1,
            retry_backoff_sec=0.0,
            client=_Always500Client(),  # type: ignore[arg-type]
        )
        raise AssertionError("Debió lanzar RuntimeError tras agotar los reintentos")
    except RuntimeError as exc:
        msg = str(exc)
        assert "HTTP 500" in msg
        assert "Model does not exist" in msg
        assert attempts_fail["count"] == 2


def test_genre_taxonomy_parallel_warmup_avoids_cold_start_race() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_tax_parallel.db"
        _seed_sample_db(db_path)
        now_iso = "2026-11-25T01:00:00+00:00"
        with get_db_connection(db_path) as conn:
            extra_tracks = [
                (
                    "E:/Music/Holder/holder/01 - Discolored.flac",
                    "01 - Discolored.flac",
                    "E:/Music",
                    "Discolored",
                    "Holder",
                    "holder",
                    "Alternative",
                    2024,
                    "FLAC",
                    "COMPLETED",
                    "DEEP",
                    3,
                    json.dumps({"bpm": 131.0, "lufs_integrated_approx": -10.2, "dynamic_range_db": 7.5, "harmonic_ratio": 0.71}),
                    0,
                    0.0,
                    0,
                    "8A",
                    "A min",
                    now_iso,
                    now_iso,
                ),
                (
                    "E:/Music/ZEXSING/AIRTIME/01 - AIRTIME.flac",
                    "01 - AIRTIME.flac",
                    "E:/Music",
                    "AIRTIME",
                    "ZEXSING",
                    "AIRTIME",
                    "Electro",
                    2026,
                    "FLAC",
                    "COMPLETED",
                    "DEEP",
                    3,
                    json.dumps({"bpm": 129.8, "lufs_integrated_approx": -10.5, "dynamic_range_db": 6.1, "harmonic_ratio": 0.77}),
                    0,
                    0.0,
                    0,
                    "9A",
                    "E min",
                    now_iso,
                    now_iso,
                ),
            ]
            for row in extra_tracks:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        file_path, file_name, folder_root, title, artist, album, genre, year,
                        format, status, preset_analyzed, preset_level, scalar_metrics_json,
                        user_play_count, user_rating, plex_view_count, camelot_code, musical_key,
                        analyzed_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    row,
                )
            conn.commit()

        orig_resolve = tax_svc.resolve_lmstudio_runtime
        orig_chat = tax_svc.call_lmstudio_chat
        state_lock = threading.Lock()
        tracker = {
            "active": 0,
            "calls": 0,
            "first_call_max_active": 0,
            "subsequent_max_active": 0,
        }
        try:
            tax_svc.resolve_lmstudio_runtime = lambda **kw: {
                "reachable": True,
                "base_url": "http://127.0.0.1:1234/v1",
                "model": "qwen/qwen3.5-9b",
                "models": ["qwen/qwen3.5-9b"],
                "error": None,
            }

            def _fake_parallel_chat(messages, **kw):
                with state_lock:
                    tracker["calls"] += 1
                    call_num = tracker["calls"]
                    tracker["active"] += 1
                    if call_num == 1:
                        tracker["first_call_max_active"] = max(tracker["first_call_max_active"], tracker["active"])
                    else:
                        tracker["subsequent_max_active"] = max(tracker["subsequent_max_active"], tracker["active"])
                try:
                    time.sleep(0.06)
                    if call_num == 1:
                        with state_lock:
                            tracker["first_call_max_active"] = max(tracker["first_call_max_active"], tracker["active"])
                    else:
                        with state_lock:
                            tracker["subsequent_max_active"] = max(tracker["subsequent_max_active"], tracker["active"])
                    return {
                        "content": json.dumps(
                            {
                                "macro_genre_id": 4,
                                "macro_genre": "Electrónica",
                                "clean_subgenres": ["Synthwave", "Electro"],
                                "confidence": 0.9,
                                "rationale": "Clasificación de prueba.",
                            }
                        ),
                        "finish_reason": "stop",
                        "model": "qwen/qwen3.5-9b",
                        "latency_ms": 12.0,
                    }
                finally:
                    with state_lock:
                        tracker["active"] -= 1

            tax_svc.call_lmstudio_chat = _fake_parallel_chat

            orig_max_conc = os.environ.get("SONIC_ANIMA_LLM_MAX_CONCURRENCY")
            os.environ["SONIC_ANIMA_LLM_MAX_CONCURRENCY"] = "4"
            orch = tax_svc.GenreTaxonomyOrchestrator(db_path=db_path)
            orch.start(concurrency=4)
            for _ in range(100):
                st = orch.get_status(include_summary=False)
                if not st["is_running"]:
                    break
                time.sleep(0.03)

            st_final = orch.get_status(include_summary=True)
            assert st_final["state"] == "COMPLETED"
            assert st_final["processed_albums"] == 4
            assert st_final["failed_albums"] == 0
            assert tracker["first_call_max_active"] == 1
            assert tracker["subsequent_max_active"] >= 2
        finally:
            if orig_max_conc is None:
                os.environ.pop("SONIC_ANIMA_LLM_MAX_CONCURRENCY", None)
            else:
                os.environ["SONIC_ANIMA_LLM_MAX_CONCURRENCY"] = orig_max_conc
            tax_svc.resolve_lmstudio_runtime = orig_resolve
            tax_svc.call_lmstudio_chat = orig_chat


def test_lmstudio_api_key_settings_and_headers() -> None:
    store: dict[str, str] = {}
    orig_agent_get = chatbot_svc.get_app_setting
    orig_llm_get = llm_svc.get_app_setting
    orig_llm_set = llm_svc.set_app_setting
    orig_httpx_client_lms = lms_client.httpx.Client
    orig_httpx_client_llm = llm_svc.httpx.Client

    def _fake_get(key: str, default: str = "") -> str:
        return store.get(key, default)

    def _fake_set(key: str, value: str) -> None:
        store[key] = value

    try:
        chatbot_svc.get_app_setting = _fake_get
        llm_svc.get_app_setting = _fake_get
        llm_svc.set_app_setting = _fake_set

        assert chatbot_svc.get_local_llm_auth_headers() == {}
        st_empty = llm_svc.get_lyrics_settings()
        assert st_empty["has_llm_api_key"] is False
        assert st_empty["llm_api_key_masked"] == ""

        fake_key = "sk-lm-test-key-12345678"
        st_saved = llm_svc.update_lyrics_settings(llm_api_key=f"  {fake_key}  ")
        assert st_saved["has_llm_api_key"] is True
        assert st_saved["llm_api_key_masked"] == "sk-l...5678"
        assert chatbot_svc.get_local_llm_auth_headers() == {
            "Authorization": f"Bearer {fake_key}"
        }

        captured_headers: list[dict] = []

        class _MockResp:
            def __init__(self, status_code: int, payload: dict) -> None:
                self.status_code = status_code
                self._payload = payload

            def json(self) -> dict:
                return self._payload

        class _CapturingClient:
            def __init__(self, *args, **kwargs) -> None:
                captured_headers.append(dict(kwargs.get("headers") or {}))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def get(self, url: str):
                return _MockResp(200, {"data": [{"id": "qwen/qwen3.5-9b"}]})

            def post(self, url: str, json: dict):
                return _MockResp(
                    200,
                    {
                        "choices": [
                            {"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}
                        ]
                    },
                )

        lms_client.httpx.Client = _CapturingClient
        llm_svc.httpx.Client = _CapturingClient

        res = lms_client.call_lmstudio_chat(
            [{"role": "user", "content": "hola"}],
            base_url="http://127.0.0.1:1234/v1",
            model_name="qwen/qwen3.5-9b",
        )
        assert res["content"] == '{"ok": true}'

        orig_socket_conn = llm_svc.socket.create_connection

        class _DummySock:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        llm_svc.socket.create_connection = lambda *a, **kw: _DummySock()
        try:
            reachable, models, _ = llm_svc._probe_single_llm_url("http://127.0.0.1:1234/v1")
            assert reachable is True
            assert models == ["qwen/qwen3.5-9b"]
        finally:
            llm_svc.socket.create_connection = orig_socket_conn

        assert len(captured_headers) == 2
        assert all(
            h.get("Authorization") == f"Bearer {fake_key}" for h in captured_headers
        )

        st_cleared = llm_svc.update_lyrics_settings(llm_api_key="")
        assert st_cleared["has_llm_api_key"] is False
        assert st_cleared["llm_api_key_masked"] == ""
        assert chatbot_svc.get_local_llm_auth_headers() == {}
    finally:
        chatbot_svc.get_app_setting = orig_agent_get
        llm_svc.get_app_setting = orig_llm_get
        llm_svc.set_app_setting = orig_llm_set
        lms_client.httpx.Client = orig_httpx_client_lms
        llm_svc.httpx.Client = orig_httpx_client_llm


def test_lan_url_sanitization_and_explicit_probe_no_hijack() -> None:
    assert chatbot_svc.sanitize_llm_base_url("192.0.2.10:1234") == "http://192.0.2.10:1234/v1"
    assert chatbot_svc.sanitize_llm_base_url("http://192.0.2.10:11434/") == "http://192.0.2.10:11434"
    assert chatbot_svc.sanitize_llm_base_url("192.0.2.10:1234/v1/") == "http://192.0.2.10:1234/v1"
    assert chatbot_svc.sanitize_llm_base_url("   ") == ""

    store: dict[str, str] = {
        "lyrics_llm_backend": "ollama",
        "lyrics_ollama_base_url": "http://192.0.2.10:1234/v1",
    }
    orig_get = llm_svc.get_app_setting
    orig_probe_single = llm_svc._probe_single_llm_url
    probed_urls: list[str] = []

    def _fake_get(key: str, default: str = "") -> str:
        return store.get(key, default)

    def _fake_probe_single(url: str):
        probed_urls.append(url)
        if "192.0.2.10" in url:
            return False, [], url
        return True, ["qwen/qwen3.5-9b"], url

    try:
        llm_svc.get_app_setting = _fake_get
        llm_svc._probe_single_llm_url = _fake_probe_single
        llm_svc.invalidate_llm_probe_cache()

        # En modo explícito ("ollama"), NO debe hacer fallback a localhost si la IP LAN está caída
        ok, models, active_url = llm_svc.probe_local_llm_server("192.0.2.10:1234", use_cache=False)
        assert ok is False
        assert models == []
        assert active_url == "http://192.0.2.10:1234/v1"
        assert probed_urls == ["http://192.0.2.10:1234/v1"]

        # En modo "auto", SÍ hace fallback a localhost
        probed_urls.clear()
        store["lyrics_llm_backend"] = "auto"
        ok_auto, models_auto, active_auto = llm_svc.probe_local_llm_server("192.0.2.10:1234", use_cache=False)
        assert ok_auto is True
        assert models_auto == ["qwen/qwen3.5-9b"]
        assert active_auto == "http://localhost:1234/v1"
    finally:
        llm_svc.get_app_setting = orig_get
        llm_svc._probe_single_llm_url = orig_probe_single
        llm_svc.invalidate_llm_probe_cache()


def test_xml_tool_call_fallback_sync_and_stream() -> None:
    import asyncio

    tools_schema = [
        {
            "type": "function",
            "function": {
                "name": "search_tracks_hybrid",
                "description": "Busca canciones.",
                "parameters": {"type": "object", "properties": {"lyric_query": {"type": "string"}}},
            },
        }
    ]
    sample_messages = [
        {"role": "system", "content": "Eres un asistente musical."},
        {"role": "user", "content": "Busca canciones de lluvia."},
    ]

    # 1. Prueba síncrona: primer POST con tools -> 400; segundo sin tools -> <tool_call>; turno 2 cacheado
    sync_calls: list[dict] = []

    class _SyncResp:
        def __init__(self, status_code: int, body: dict) -> None:
            self.status_code = status_code
            self._body = body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict:
            return self._body

    class _SyncClient:
        def post(self, url: str, json: dict):
            sync_calls.append(json)
            if "tools" in json:
                return _SyncResp(400, {"error": "tools not supported for arch qwen4exp"})
            if any(
                m.get("role") == "user" and "<tool_response" in str(m.get("content") or "")
                for m in json["messages"]
            ):
                return _SyncResp(
                    200,
                    {"choices": [{"message": {"content": "Encontré lluvia."}, "finish_reason": "stop"}]},
                )
            return _SyncResp(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": '<tool_call>{"name": "search_tracks_hybrid", "arguments": {"lyric_query": "lluvia"}}</tool_call>'
                            },
                            "finish_reason": "stop",
                        }
                    ]
                },
            )

    with chatbot_svc._XML_TOOL_FALLBACK_LOCK:
        chatbot_svc._XML_TOOL_FALLBACK_MODELS.clear()

    content1, tcs1, fr1 = chatbot_svc._call_llm_with_tools_sync(
        messages=sample_messages,
        base_url="http://192.0.2.10:1234/v1",
        model_name="qwen/qwen4-35b-a3b",
        tools=tools_schema,
        max_tokens=512,
        num_ctx=32768,
        client=_SyncClient(),
    )
    assert fr1 == "stop"
    assert len(tcs1) == 1
    assert tcs1[0]["function"]["name"] == "search_tracks_hybrid"
    assert content1 == ""
    assert len(sync_calls) == 2  # primer intento con tools (400) + reintento XML

    # Segundo turno: ya cacheado, envía directamente sin tools y convierte role='tool' -> <tool_response>
    msgs_turn2 = sample_messages + [
        {"role": "assistant", "content": "", "tool_calls": tcs1},
        {"role": "tool", "tool_call_id": tcs1[0]["id"], "name": "search_tracks_hybrid", "content": '{"tracks": []}'},
    ]
    content2, tcs2, _ = chatbot_svc._call_llm_with_tools_sync(
        messages=msgs_turn2,
        base_url="http://192.0.2.10:1234/v1",
        model_name="qwen/qwen4-35b-a3b",
        tools=tools_schema,
        max_tokens=512,
        num_ctx=32768,
        client=_SyncClient(),
    )
    assert tcs2 == []
    assert content2 == "Encontré lluvia."
    assert len(sync_calls) == 3  # sin roundtrip 400 extra
    assert all(m["role"] != "tool" for m in sync_calls[2]["messages"])

    # 2. Prueba streaming SSE asíncrona con 400 inicial -> fallback XML
    with chatbot_svc._XML_TOOL_FALLBACK_LOCK:
        chatbot_svc._XML_TOOL_FALLBACK_MODELS.clear()

    stream_payloads: list[dict] = []

    class _MockStreamResp:
        def __init__(self, status_code: int, lines: list[str]) -> None:
            self.status_code = status_code
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

    class _MockAsyncClient:
        def stream(self, method: str, url: str, json: dict):
            stream_payloads.append(json)
            if "tools" in json:
                return _MockStreamResp(400, [])
            sse_lines = [
                'data: {"choices":[{"delta":{"content":"<tool_call>{\\"name\\": \\"search_tracks_hybrid\\", "}}]}',
                'data: {"choices":[{"delta":{"content":"\\"arguments\\": {\\"lyric_query\\": \\"tormenta\\"}}</tool_call>"},"finish_reason":"stop"}]}',
                "data: [DONE]",
            ]
            return _MockStreamResp(200, sse_lines)

    async def _run_stream():
        events = []
        async for ev in chatbot_svc._stream_llm_turn_with_tools(
            messages=sample_messages,
            base_url="http://192.0.2.10:1234/v1",
            model_name="qwen/qwen4-35b-a3b",
            tools=tools_schema,
            max_tokens=512,
            num_ctx=32768,
            async_client=_MockAsyncClient(),
        ):
            events.append(ev)
        return events

    stream_events = asyncio.run(_run_stream())
    turn_end = next(e for e in stream_events if e["kind"] == "turn_end")
    assert len(stream_payloads) == 2
    assert len(turn_end["tool_calls"]) == 1
    assert turn_end["tool_calls"][0]["function"]["name"] == "search_tracks_hybrid"
    assert '"tormenta"' in turn_end["tool_calls"][0]["function"]["arguments"]
    assert not any(e["kind"] == "delta" and "<tool_call>" in e["content"] for e in stream_events)


def test_server_vram_profile_and_library_path_migration() -> None:
    import os
    import sqlite3
    import types
    import torch
    import migrate_library_paths as mlp
    import services.audio_llm_service as audio_svc
    import services.neural_rag_engine as rag_svc

    # 1. Perfil automático de dispositivo RAG (12 GB -> CPU, 24 GB -> CUDA) y override por env
    orig_cuda_avail = torch.cuda.is_available
    orig_cuda_props = torch.cuda.get_device_properties
    orig_rag_env = os.environ.get("SONIC_ANIMA_RAG_DEVICE")
    orig_audio_env = os.environ.get("SONIC_ANIMA_AUDIO_LAB_QUANT")
    try:
        torch.cuda.is_available = lambda: True

        torch.cuda.get_device_properties = lambda idx=0: types.SimpleNamespace(
            total_memory=int(12.0 * (1024 ** 3))
        )
        os.environ["SONIC_ANIMA_RAG_DEVICE"] = "auto"
        dev_12, fp16_12 = rag_svc._detect_torch_device()
        assert str(dev_12) == "cpu" and fp16_12 is False

        os.environ["SONIC_ANIMA_RAG_DEVICE"] = "cuda"
        dev_forced, fp16_forced = rag_svc._detect_torch_device()
        assert str(dev_forced) == "cuda" and fp16_forced is True

        torch.cuda.get_device_properties = lambda idx=0: types.SimpleNamespace(
            total_memory=int(24.0 * (1024 ** 3))
        )
        os.environ["SONIC_ANIMA_RAG_DEVICE"] = "auto"
        dev_24, fp16_24 = rag_svc._detect_torch_device()
        assert str(dev_24) == "cuda" and fp16_24 is True

        # 2. Cuantización automática 4-bit en AudioLab para GPU < 18 GB
        os.environ.pop("SONIC_ANIMA_AUDIO_LAB_QUANT", None)
        assert audio_svc._should_use_4bit_quant("float16") is False
        assert audio_svc._should_use_4bit_quant("4bit") is True

        torch.cuda.get_device_properties = lambda idx=0: types.SimpleNamespace(
            total_memory=int(12.0 * (1024 ** 3))
        )
        assert audio_svc._should_use_4bit_quant("float16") is True
        os.environ["SONIC_ANIMA_AUDIO_LAB_QUANT"] = "fp16"
        assert audio_svc._should_use_4bit_quant("float16") is False
    finally:
        torch.cuda.is_available = orig_cuda_avail
        torch.cuda.get_device_properties = orig_cuda_props
        if orig_rag_env is None:
            os.environ.pop("SONIC_ANIMA_RAG_DEVICE", None)
        else:
            os.environ["SONIC_ANIMA_RAG_DEVICE"] = orig_rag_env
        if orig_audio_env is None:
            os.environ.pop("SONIC_ANIMA_AUDIO_LAB_QUANT", None)
        else:
            os.environ["SONIC_ANIMA_AUDIO_LAB_QUANT"] = orig_audio_env

    # 3. Migración de rutas SMB -> disco local y URLs locales en SQLite temporal
    import contextlib

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "migrate_test.db"
        init_db(db_path)
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO tracks (file_path, file_name, folder_root, title, artist, album, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        r"\\192.0.2.10\d\Music\Opeth\Blackwater Park\01.flac",
                        "01.flac",
                        r"\\192.0.2.10\d\Music",
                        "The Leper Affinity",
                        "Opeth",
                        "Blackwater Park",
                        "2026-12-06T00:00:00Z",
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO user_plex_ratings (track_id, plex_key, file_path, file_path_norm, user_rating, updated_at)
                    VALUES (1, 'pk1', ?, ?, 4.5, '2026-12-06T00:00:00Z');
                    """,
                    (
                        r"\\192.0.2.10\d\Music\Opeth\Blackwater Park\01.flac",
                        "//192.0.2.10/d/music/opeth/blackwater park/01.flac",
                    ),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES ('last_folder_path', ?, '2026-12-06T00:00:00Z');",
                    (r"\\192.0.2.10\d\Music",),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES ('recent_folders', ?, '2026-12-06T00:00:00Z');",
                    (json.dumps([r"\\192.0.2.10\d\Music"]),),
                )

        dry = mlp.migrate_library_paths(
            db_path=db_path,
            from_prefix=r"\\192.0.2.10\d\Music",
            to_prefix=r"D:\Music",
            plex_url="http://127.0.0.1:32400",
            llm_url="127.0.0.1:1234",
            apply=False,
            skip_disk_check=True,
        )
        assert dry["applied"] is False
        assert dry["tracks_matched"] == 1
        assert dry["plex_ratings_matched"] == 1

        applied = mlp.migrate_library_paths(
            db_path=db_path,
            from_prefix=r"\\192.0.2.10\d\Music",
            to_prefix=r"D:\Music",
            plex_url="http://127.0.0.1:32400",
            llm_url="127.0.0.1:1234",
            apply=True,
            backup=True,
            skip_disk_check=True,
        )
        assert applied["applied"] is True
        assert applied["backup_path"] and Path(applied["backup_path"]).exists()
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            tr = conn.execute("SELECT file_path, folder_root FROM tracks WHERE id = 1;").fetchone()
            assert tr[0] == r"D:\Music\Opeth\Blackwater Park\01.flac"
            assert tr[1] == r"D:\Music"
            pr = conn.execute("SELECT file_path, file_path_norm FROM user_plex_ratings WHERE id = 1;").fetchone()
            assert pr[0] == r"D:\Music\Opeth\Blackwater Park\01.flac"
            assert pr[1] == "d:/music/opeth/blackwater park/01.flac"
            settings = dict(conn.execute("SELECT key, value FROM app_settings;").fetchall())
            assert settings["last_folder_path"] == r"D:\Music"
            assert settings["plex_server_url"] == "http://127.0.0.1:32400"
            assert settings["lyrics_ollama_base_url"] == "http://127.0.0.1:1234/v1"


def test_unified_lmstudio_load_context_and_ttl() -> None:
    import asyncio
    from services import lmstudio_client as lms_client

    lms_client.invalidate_lmstudio_model_cache()
    events: list[tuple[str, str, dict | None]] = []
    ctx_state = {"val": 16384}

    class _Resp:
        def __init__(self, status_code: int, payload: dict) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self) -> dict:
            return self._payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _SyncMockClient:
        def get(self, url: str):
            events.append(("GET", url, None))
            return _Resp(
                200,
                {
                    "models": [
                        {
                            "type": "llm",
                            "key": "google/gemma-4-12b-qat",
                            "max_context_length": 262144,
                            "loaded_instances": (
                                [
                                    {
                                        "id": "google/gemma-4-12b-qat",
                                        "config": {"context_length": ctx_state["val"]},
                                    }
                                ]
                                if ctx_state["val"] > 0
                                else []
                            ),
                        }
                    ]
                },
            )

        def post(self, url: str, json: dict):
            events.append(("POST", url, json))
            if url.endswith("/api/v1/models/unload"):
                ctx_state["val"] = 0
                return _Resp(200, {"ok": True})
            if url.endswith("/api/v1/models/load"):
                ctx_state["val"] = int(json.get("context_length", 32768))
                return _Resp(200, {"config": {"context_length": ctx_state["val"]}})
            return _Resp(
                200,
                {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}]},
            )

    res = lms_client.call_lmstudio_chat(
        [{"role": "user", "content": "hola"}],
        base_url="http://192.0.2.10:1234/v1",
        model_name="google/gemma-4-12b-qat",
        num_ctx=32768,
        client=_SyncMockClient(),
    )
    assert res["content"] == '{"ok": true}'
    assert [(m, u.split("1234", 1)[1]) for m, u, _ in events] == [
        ("GET", "/api/v1/models"),
        ("POST", "/api/v1/models/unload"),
        ("POST", "/api/v1/models/load"),
        ("POST", "/v1/chat/completions"),
    ]
    assert events[2][2] == {
        "model": "google/gemma-4-12b-qat",
        "context_length": 32768,
        "flash_attention": True,
    }
    assert events[3][2]["ttl"] == 1800

    # Second call hits 15s verified cache -> no GET/unload/load
    events.clear()
    lms_client.call_lmstudio_chat(
        [{"role": "user", "content": "otra"}],
        base_url="http://192.0.2.10:1234/v1",
        model_name="google/gemma-4-12b-qat",
        num_ctx=32768,
        client=_SyncMockClient(),
    )
    assert [(m, u.split("1234", 1)[1]) for m, u, _ in events] == [
        ("POST", "/v1/chat/completions"),
    ]

    # Async helper after cache invalidation detects 32768 -> no reload
    lms_client.invalidate_lmstudio_model_cache()
    async_events: list[tuple[str, str]] = []

    class _AsyncMockClient:
        async def get(self, url: str):
            async_events.append(("GET", url))
            return _Resp(
                200,
                {
                    "models": [
                        {
                            "type": "llm",
                            "key": "google/gemma-4-12b-qat",
                            "max_context_length": 262144,
                            "loaded_instances": [
                                {
                                    "id": "google/gemma-4-12b-qat",
                                    "config": {"context_length": 32768},
                                }
                            ],
                        }
                    ]
                },
            )

        async def post(self, url: str, json: dict):
            async_events.append(("POST", url))
            return _Resp(200, {"ok": True})

    ctx_async = asyncio.run(
        lms_client.ensure_lmstudio_model_loaded_async(
            "http://192.0.2.10:1234/v1",
            "google/gemma-4-12b-qat",
            context_length=32768,
            async_client=_AsyncMockClient(),
        )
    )
    assert ctx_async == 32768
    assert len(async_events) == 1 and async_events[0][0] == "GET"


if __name__ == "__main__":
    test_lmstudio_client_parsing_and_fallback()
    test_genre_taxonomy_db_and_orchestrator()
    test_discover_advisor_on_demand_and_cache()
    test_lmstudio_client_retries_transient_500_and_surfaces_error_detail()
    test_genre_taxonomy_parallel_warmup_avoids_cold_start_race()
    test_lmstudio_api_key_settings_and_headers()
    test_lan_url_sanitization_and_explicit_probe_no_hijack()
    test_xml_tool_call_fallback_sync_and_stream()
    test_server_vram_profile_and_library_path_migration()
    test_unified_lmstudio_load_context_and_ttl()
    print("ALL LMSTUDIO FEATURES TESTS PASSED")
