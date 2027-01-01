"""Suite de Pruebas Unitarias y de Integración para el Laboratorio Acústico (TASK-022)."""

import json
import os
import sys
import unittest
from pathlib import Path

# Añadir el backend al path de Python
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from main import app
from config import DB_PATH
from database import fetch_track_by_id, init_db, search_tracks_simple, save_audio_llm_tags
from services.audio_llm_service import (
    audio_llm_service,
    extract_audio_slice,
    get_vram_telemetry,
)


class TestAudioLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._created_empty_db = not DB_PATH.exists()
        init_db()
        cls.client = TestClient(app)
        # Buscar una pista real de la base de datos para pruebas
        tracks = search_tracks_simple("", limit=5)
        cls.test_track = tracks[0] if tracks else None

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        if getattr(cls, "_created_empty_db", False):
            for suffix in ("", "-wal", "-shm"):
                Path(f"{DB_PATH}{suffix}").unlink(missing_ok=True)

    def test_01_vram_telemetry(self):
        """Verifica que la telemetría de GPU y VRAM reporte métricas válidas."""
        vram = get_vram_telemetry()
        self.assertIn("is_cuda_available", vram)
        self.assertIn("device_name", vram)
        self.assertIn("vram_allocated_mb", vram)
        self.assertIn("vram_total_mb", vram)
        self.assertIn("vram_free_mb", vram)

        if vram["is_cuda_available"]:
            self.assertIn("RTX", vram["device_name"])
            self.assertGreater(vram["vram_total_mb"], 10000)
            self.assertGreaterEqual(vram["vram_free_mb"], 0)

    def test_02_extract_audio_slice(self):
        """Verifica la extracción física de un segmento de audio y remuestreo a 16 kHz."""
        if not self.test_track:
            self.skipTest("No hay pistas en la base de datos para la prueba.")

        row = fetch_track_by_id(self.test_track["id"])
        file_path = row["file_path"]

        if not os.path.exists(file_path):
            self.skipTest(f"El archivo físico {file_path} no está disponible.")

        # 1. Extracción estándar de 15 segundos
        audio, info = extract_audio_slice(file_path, start_sec=0.0, duration_sec=15.0, target_sr=16000)
        self.assertEqual(info["target_sr"], 16000)
        self.assertEqual(info["start_sec"], 0.0)
        self.assertGreater(len(audio), 0)
        self.assertEqual(audio.ndim, 1)  # Mono
        self.assertAlmostEqual(len(audio), int(info["actual_duration_sec"] * 16000), delta=1600)

        # 2. Extracción con offset
        audio2, info2 = extract_audio_slice(file_path, start_sec=10.0, duration_sec=10.0, target_sr=16000)
        self.assertEqual(info2["start_sec"], 10.0)
        self.assertGreater(len(audio2), 0)

    def test_03_extract_audio_slice_boundary_handling(self):
        """Verifica que un start_sec fuera de rango no rompa la extracción."""
        if not self.test_track:
            self.skipTest("No hay pistas en la base de datos.")

        row = fetch_track_by_id(self.test_track["id"])
        file_path = row["file_path"]
        if not os.path.exists(file_path):
            self.skipTest(f"Archivo no disponible: {file_path}")

        # Pedir un inicio a 99999 segundos (debe reajustar a 0 sin excepción)
        audio, info = extract_audio_slice(file_path, start_sec=99999.0, duration_sec=5.0, target_sr=16000)
        self.assertGreater(len(audio), 0)
        self.assertEqual(info["start_sec"], 0.0)

    def test_04_search_tracks_simple(self):
        """Verifica las búsquedas de canciones en SQLite."""
        # 1. Búsqueda sin coincidencias (siempre válida incluso en BD vacía)
        empty_res = search_tracks_simple("___no_such_track_xyz_123___", limit=5)
        self.assertEqual(len(empty_res), 0)

        if not self.test_track:
            self.skipTest("No hay pistas en la base de datos para la prueba.")

        # 2. Búsqueda vacía (primeras N canciones)
        results = search_tracks_simple("", limit=10)
        self.assertLessEqual(len(results), 10)
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertIn("id", r)
            self.assertIn("title", r)
            self.assertIn("artist", r)
            self.assertIn("genre", r)

        # 3. Búsqueda con término
        term = results[0]["title"][:4]
        filtered = search_tracks_simple(term, limit=5)
        self.assertGreater(len(filtered), 0)

    def test_05_all_presets_dsp_synthesis(self):
        """Verifica que todos los presets de análisis funcionen correctamente."""
        if not self.test_track:
            self.skipTest("No hay pistas disponibles.")

        presets = ["genre_breakdown", "instrumentation", "production_critique", "vocal_analysis", "json_tags", "custom"]
        for p in presets:
            res = audio_llm_service.query(
                track_id=self.test_track["id"],
                preset=p,
                custom_prompt="Verificación de prueba unitaria",
                allow_simulation=True,
            )
            self.assertEqual(res.preset_used, p)
            self.assertGreater(len(res.analysis_text), 20)
            self.assertGreater(res.execution_time_sec, 0)

            if p == "json_tags":
                self.assertIsNotNone(res.parsed_json)
                self.assertIn("primary_genre", res.parsed_json)
                self.assertIn("tags", res.parsed_json)
                self.assertIsInstance(res.parsed_json["tags"], list)

    def test_06_try_parse_json(self):
        """Verifica la robustez del parser JSON ante diferentes formatos de salida."""
        # 1. JSON puro
        valid_json = '{"primary_genre": "Rock", "tags": ["Guitar", "Energetic"]}'
        p1 = audio_llm_service._try_parse_json(valid_json)
        self.assertIsNotNone(p1)
        self.assertEqual(p1["primary_genre"], "Rock")

        # 2. JSON envuelto en markdown ```json ... ```
        md_json = 'Aquí está el resultado:\n```json\n{"primary_genre": "Jazz", "tags": ["Saxophone"]}\n```\nFin.'
        p2 = audio_llm_service._try_parse_json(md_json)
        self.assertIsNotNone(p2)
        self.assertEqual(p2["primary_genre"], "Jazz")

        # 3. Texto con llaves sin bloque markdown
        embedded_json = 'Texto inicial {"tempo_bpm_estimate": 128} texto final'
        p3 = audio_llm_service._try_parse_json(embedded_json)
        self.assertIsNotNone(p3)
        self.assertEqual(p3["tempo_bpm_estimate"], 128)

        # 4. Texto inválido
        invalid = "Esto no contiene JSON en absoluto"
        p4 = audio_llm_service._try_parse_json(invalid)
        self.assertIsNone(p4)

    def test_07_save_audio_llm_tags(self):
        """Verifica la persistencia atómica de tags en SQLite."""
        if not self.test_track:
            self.skipTest("No hay pistas disponibles.")

        tid = self.test_track["id"]
        test_tags = ["TestTag_Unit_Alpha", "TestTag_Unit_Beta"]
        save_audio_llm_tags(
            track_id=tid,
            tags=test_tags,
            primary_genre="Prueba Unitaria Genre",
            subgenres=["Subgenre A"],
            critique_summary="Producción excelente test",
            model_id="qwen2_audio",
        )

        # Leer de nuevo desde SQLite
        updated = fetch_track_by_id(tid)
        ext = updated.get("external_metadata") or {}

        # Verificar sección audio_llm
        self.assertIn("audio_llm", ext)
        self.assertEqual(ext["audio_llm"]["model"], "qwen2_audio")
        self.assertEqual(ext["audio_llm"]["primary_genre"], "Prueba Unitaria Genre")

        # Verificar que los tags se agregaron a combined_tags
        combined = ext.get("combined_tags") or []
        combined_names = [t.get("name") for t in combined if isinstance(t, dict)]
        self.assertIn("TestTag_Unit_Alpha", combined_names)
        self.assertIn("TestTag_Unit_Beta", combined_names)

    def test_08_api_endpoints_status_and_search(self):
        """Verifica los endpoints HTTP /api/audio-lab/status y /search."""
        # 1. Status
        r = self.client.get("/api/audio-lab/status")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("status", data)
        self.assertIn("available_models", data)
        self.assertGreater(len(data["available_models"]), 0)

        # 2. Search
        r2 = self.client.get("/api/audio-lab/tracks/search?q=&limit=5")
        self.assertEqual(r2.status_code, 200)
        tracks = r2.json()
        self.assertIsInstance(tracks, list)
        self.assertLessEqual(len(tracks), 5)

    def test_09_api_query_and_errors(self):
        """Verifica el endpoint HTTP /api/audio-lab/query con casos de éxito y de error."""
        if not self.test_track:
            self.skipTest("No hay pistas disponibles.")

        # 1. Consulta válida con simulación permitida
        req_body = {
            "track_id": self.test_track["id"],
            "model_id": "qwen2_audio",
            "preset": "genre_breakdown",
            "start_sec": 0.0,
            "duration_sec": 15.0,
            "allow_simulation": True,
        }
        r = self.client.post("/api/audio-lab/query", json=req_body)
        self.assertEqual(r.status_code, 200)
        res = r.json()
        self.assertEqual(res["track_id"], self.test_track["id"])
        self.assertIn("analysis_text", res)

        # 2. Consulta con track_id inexistente (debe devolver 404)
        bad_req = {**req_body, "track_id": 99999999}
        r_bad = self.client.post("/api/audio-lab/query", json=bad_req)
        self.assertEqual(r_bad.status_code, 404)

        # 3. Consulta sin simulación cuando el modelo no está cargado (debe devolver 400)
        if audio_llm_service.status != "loaded":
            no_sim_req = {**req_body, "allow_simulation": False}
            r_no_sim = self.client.post("/api/audio-lab/query", json=no_sim_req)
            self.assertEqual(r_no_sim.status_code, 400)

    def test_10_sequential_batch_execution(self):
        """Verifica la ejecución secuencial de múltiples presets con persistencia simulada."""
        if not self.test_track:
            self.skipTest("No hay pistas disponibles.")

        selected_batch = ["genre_breakdown", "instrumentation", "json_tags"]
        batch_results = []

        for p in selected_batch:
            res = audio_llm_service.query(
                track_id=self.test_track["id"],
                preset=p,
                allow_simulation=True,
            )
            self.assertEqual(res.preset_used, p)
            batch_results.append(res)

        self.assertEqual(len(batch_results), 3)
        self.assertIsNotNone(batch_results[2].parsed_json)
        self.assertIn("tags", batch_results[2].parsed_json)


if __name__ == "__main__":
    unittest.main()

