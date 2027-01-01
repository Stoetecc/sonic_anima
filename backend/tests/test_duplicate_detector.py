"""Tests para el detector de duplicados acústicos, directos y remixes (#51)."""

from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import get_db_connection, init_db
from services.duplicate_detector_service import scan_acoustic_duplicates


def _unit_vec(base: np.ndarray, noise_idx: int = -1, eps: float = 0.0) -> bytes:
    v = base.astype(np.float32).copy()
    if noise_idx >= 0 and eps > 0.0:
        v[noise_idx] += eps
    v = v / np.linalg.norm(v)
    return v.tobytes()


class TestDuplicateDetector(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_dups.db"
        init_db(self.db_path)

        rng = np.random.default_rng(42)
        b_exact = rng.normal(0, 1, 512).astype(np.float32)
        b_live = rng.normal(0, 1, 512).astype(np.float32)
        b_remix = rng.normal(0, 1, 512).astype(np.float32)
        now = datetime.now(timezone.utc).isoformat()

        rows = [
            # Exact / transcode: FLAC Hi-Res vs MP3 320
            (1, "M:\\a.flac", "a.flac", "Neon Pulse", "Synth Duo", "Night", "FLAC", 1800, 96000, 24, 48_000_000, 0, 4.5, 20, '{"duration_sec": 240.0}', _unit_vec(b_exact)),
            (2, "M:\\a.mp3", "a.mp3", "Neon Pulse", "Synth Duo", "Night", "MP3", 320, 44100, 16, 9_600_000, 0, 3.0, 5, '{"duration_sec": 240.4}', _unit_vec(b_exact, 0, 0.02)),
            # Live version
            (3, "M:\\b.flac", "b.flac", "Solar Wind", "Echo Band", "Sky", "FLAC", 900, 44100, 16, 28_000_000, 0, 4.0, 12, '{"duration_sec": 210.0}', _unit_vec(b_live)),
            (4, "M:\\b_live.flac", "b_live.flac", "Solar Wind (Live)", "Echo Band", "Tour", "FLAC", 950, 44100, 16, 31_000_000, 1, 3.5, 4, '{"duration_sec": 225.0}', _unit_vec(b_live, 1, 0.08)),
            # Remix version
            (5, "M:\\c.flac", "c.flac", "Midnight Drive", "Wave Co", "Road", "FLAC", 920, 44100, 16, 25_000_000, 0, 4.0, 10, '{"duration_sec": 200.0}', _unit_vec(b_remix)),
            (6, "M:\\c_rmx.mp3", "c_rmx.mp3", "Midnight Drive (Extended Remix)", "Wave Co", "Club", "MP3", 320, 44100, 16, 12_000_000, 0, 4.0, 8, '{"duration_sec": 310.0}', _unit_vec(b_remix, 2, 0.09)),
        ]
        with get_db_connection(self.db_path) as conn:
            for r in rows:
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, file_path, file_name, title, artist, album, format,
                        bitrate_kbps, sample_rate, bit_depth, file_size_bytes,
                        is_live, user_rating, user_play_count, scalar_metrics_json,
                        deep_embedding_blob, status, preset_analyzed, preset_level, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMPLETED', 'DEEP', 2, ?);
                    """,
                    (*r, now),
                )
            conn.commit()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_detects_and_classifies_groups_lossless_first(self) -> None:
        res = scan_acoustic_duplicates(space="clap", min_similarity=0.94, db_path=self.db_path)
        self.assertEqual(res["scanned_tracks"], 6)
        self.assertEqual(res["total_groups"], 3)

        by_type = {g["relationship_type"]: g for g in res["groups"]}
        self.assertIn("exact_or_transcode", by_type)
        self.assertIn("live_or_acoustic", by_type)
        self.assertIn("remix_or_edit", by_type)

        # El keeper del transcode debe ser el FLAC Hi-Res (id=1), no el MP3 (id=2)
        exact = by_type["exact_or_transcode"]
        self.assertEqual(exact["recommended_keeper_id"], 1)
        self.assertEqual(exact["reclaimable_bytes"], 9_600_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
