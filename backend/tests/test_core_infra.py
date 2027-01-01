"""Pruebas rápidas de infraestructura núcleo (Fase 1): CORS, confirmaciones destructivas, is_active, LRU, IPC y notificaciones."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient

import main as backend_main
from services import audio_streamer, dsp_extractor, ipc_manager, notification_service
from services.analysis_manager import AnalysisOrchestrator
from services.external_enrichment import EnrichmentOrchestrator, ExternalMusicEnrichmentService


class TestCoreInfra(unittest.TestCase):
    def test_is_active_properties(self) -> None:
        anal = AnalysisOrchestrator()
        self.assertFalse(anal.is_active)
        for st in ("SCANNING", "RUNNING", "PAUSED", "STOPPING"):
            anal.state = st
            self.assertTrue(anal.is_active, f"AnalysisOrchestrator.is_active debería ser True en {st}")
        anal.state = "IDLE"
        self.assertFalse(anal.is_active)

        enr = EnrichmentOrchestrator(ExternalMusicEnrichmentService())
        self.assertFalse(enr.is_active)
        for st in ("RUNNING", "PAUSED", "STOPPING"):
            enr.state = st
            self.assertTrue(enr.is_active, f"EnrichmentOrchestrator.is_active debería ser True en {st}")
        enr.state = "COMPLETED"
        self.assertFalse(enr.is_active)

    def test_unload_dsp_neural_models_resets_state(self) -> None:
        dsp_extractor._CLAP_STATE["loaded"] = True
        dsp_extractor._CLAP_STATE["model"] = object()
        dsp_extractor._MERT_STATE["loaded"] = True
        dsp_extractor._MERT_STATE["model"] = object()
        dsp_extractor._BEAT_THIS_STATE["loaded"] = True
        dsp_extractor._BEAT_THIS_STATE["model"] = object()

        dsp_extractor.unload_dsp_neural_models()

        self.assertFalse(dsp_extractor._CLAP_STATE["loaded"])
        self.assertIsNone(dsp_extractor._CLAP_STATE["model"])
        self.assertFalse(dsp_extractor._MERT_STATE["loaded"])
        self.assertIsNone(dsp_extractor._MERT_STATE["model"])
        self.assertFalse(dsp_extractor._BEAT_THIS_STATE["loaded"])
        self.assertIsNone(dsp_extractor._BEAT_THIS_STATE["model"])

    def test_waveform_mem_cache_lru_and_clear(self) -> None:
        audio_streamer.clear_waveform_mem_cache()
        old_max = audio_streamer._WAVEFORM_MEM_CACHE_MAX
        try:
            audio_streamer._WAVEFORM_MEM_CACHE_MAX = 3
            with audio_streamer._WAVEFORM_CACHE_LOCK:
                for i in range(5):
                    k = f"k{i}"
                    audio_streamer._WAVEFORM_MEM_CACHE[k] = {"peaks": [i]}
                    audio_streamer._WAVEFORM_MEM_CACHE.move_to_end(k)
                    while len(audio_streamer._WAVEFORM_MEM_CACHE) > audio_streamer._WAVEFORM_MEM_CACHE_MAX:
                        audio_streamer._WAVEFORM_MEM_CACHE.popitem(last=False)
                self.assertEqual(list(audio_streamer._WAVEFORM_MEM_CACHE.keys()), ["k2", "k3", "k4"])
        finally:
            audio_streamer._WAVEFORM_MEM_CACHE_MAX = old_max
            audio_streamer.clear_waveform_mem_cache()
        self.assertEqual(len(audio_streamer._WAVEFORM_MEM_CACHE), 0)

    def test_ipc_fail_stale_processing_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ipc_test.db"
            ipc_manager.init_ipc_db(db_path)
            with ipc_manager.get_ipc_connection(db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO ipc_commands (command, params_json, status, worker_pid, created_at, updated_at)
                    VALUES ('analysis.start', '{}', 'PROCESSING', 9999, 100.0, 100.0);
                    """
                )
                conn.commit()
            updated = ipc_manager.fail_stale_processing_commands("restarted", db_path=db_path)
            self.assertEqual(updated, 1)
            with ipc_manager.get_ipc_connection(db_path) as conn:
                row = conn.execute("SELECT status, error_message FROM ipc_commands;").fetchone()
                self.assertEqual(row[0], "FAILED")
                self.assertEqual(row[1], "restarted")

    def test_notification_service_uses_env_and_xml_escape(self) -> None:
        captured = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["env"] = kwargs.get("env", {})

        with patch.object(notification_service.subprocess, "run", side_effect=fake_run):
            with patch.object(notification_service.threading, "Thread") as mock_thread:
                def run_inline(target, daemon=True, name=""):
                    class _Inline:
                        def start(self):
                            target()
                    return _Inline()
                mock_thread.side_effect = run_inline
                notification_service.send_windows_notification("Test $(calc)", "Body <>& \"quote\"")

        self.assertIn("cmd", captured)
        script = captured["cmd"][-1]
        self.assertNotIn("$(calc)", script)
        self.assertNotIn("Body <>&", script)
        self.assertIn("SecurityElement", script)
        self.assertEqual(captured["env"].get("SONIC_TOAST_TITLE"), "Test $(calc)")
        self.assertEqual(captured["env"].get("SONIC_TOAST_MSG"), "Body <>& \"quote\"")

    def test_cors_and_destructive_guards(self) -> None:
        client = TestClient(backend_main.app)

        # Origen no permitido no debe reflejarse con credentials
        r_cors = client.options(
            "/api/health",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "DELETE",
            },
        )
        self.assertNotEqual(r_cors.headers.get("access-control-allow-origin"), "https://evil.example.com")
        self.assertNotEqual(r_cors.headers.get("access-control-allow-credentials"), "true")

        # Endpoints destructivos exigen confirmación explícita
        r_del_db = client.delete("/api/database")
        self.assertEqual(r_del_db.status_code, 400)
        r_post_clear = client.post("/api/database/clear")
        self.assertEqual(r_post_clear.status_code, 400)
        r_del_lyr = client.delete("/api/lyrics/database?target=albums")
        self.assertEqual(r_del_lyr.status_code, 400)

        # Validación de URLs en /api/traza/test y /api/plex/test
        r_traza = client.post("/api/traza/test", json={"url": "file:///etc/passwd"})
        self.assertEqual(r_traza.status_code, 400)
        r_plex_url = client.post("/api/plex/test", json={"source_mode": "api", "server_url": "ftp://evil"})
        self.assertEqual(r_plex_url.status_code, 400)
        r_plex_db = client.post("/api/plex/test", json={"source_mode": "sqlite", "db_path": "C:/temp/notadb.txt"})
        self.assertEqual(r_plex_db.status_code, 400)


if __name__ == "__main__":
    unittest.main()
