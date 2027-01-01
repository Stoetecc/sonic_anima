"""Pruebas unitarias y de contrato para el servicio y endpoint de métricas del servidor."""

import sys
import time
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402
from models import SystemMetricsResponse  # noqa: E402
from services import system_metrics  # noqa: E402


class TestSystemMetrics(unittest.TestCase):
    def test_01_collect_and_schema_validation(self) -> None:
        data = system_metrics.get_system_metrics(force_refresh=True)
        parsed = SystemMetricsResponse(**data)

        self.assertTrue(len(parsed.hostname) > 0)
        self.assertGreaterEqual(parsed.cpu_pct, 0.0)
        self.assertLessEqual(parsed.cpu_pct, 100.0)
        self.assertGreater(parsed.ram_total_gb, 0.0)
        self.assertGreaterEqual(parsed.ram_free_gb, 0.0)
        self.assertLessEqual(parsed.ram_free_gb, parsed.ram_total_gb)
        self.assertGreaterEqual(parsed.ram_used_pct, 0.0)
        self.assertLessEqual(parsed.ram_used_pct, 100.0)

        if system_metrics.pynvml is not None and system_metrics._ensure_nvml_initialized():
            self.assertTrue(parsed.gpu_available)
            self.assertIsNotNone(parsed.gpu_name)
            self.assertIsNotNone(parsed.vram_total_gb)
            self.assertIsNotNone(parsed.vram_free_gb)
            self.assertIsNotNone(parsed.gpu_util_pct)
            self.assertGreater(parsed.vram_total_gb or 0.0, 0.0)
            self.assertGreaterEqual(parsed.vram_free_gb or 0.0, 0.0)
            self.assertLessEqual(parsed.vram_free_gb or 0.0, parsed.vram_total_gb or 0.0)

    def test_02_ttl_cache_and_force_refresh(self) -> None:
        first = system_metrics.get_system_metrics(force_refresh=True)
        second = system_metrics.get_system_metrics(force_refresh=False)
        self.assertEqual(first["timestamp"], second["timestamp"])

        time.sleep(0.02)
        forced = system_metrics.get_system_metrics(force_refresh=True)
        self.assertGreater(forced["timestamp"], first["timestamp"])

    def test_03_http_endpoint(self) -> None:
        client = TestClient(app)
        resp = client.get("/api/system/metrics")
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        parsed = SystemMetricsResponse(**payload)
        self.assertGreater(parsed.ram_total_gb, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
