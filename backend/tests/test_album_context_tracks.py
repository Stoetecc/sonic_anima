"""Tests para análisis contextual de pistas con perfil de álbum (#37 / TASK-037)."""

from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import unittest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import (
    fetch_album_context_map_for_tracks,
    fetch_tracks_for_lyrics_llm,
    get_db_connection,
    init_db,
    save_album_lyrics_llm_atomic,
    save_track_lyrics_atomic,
)
from services.lyrics_llm_service import (
    _build_extraction_messages,
    _lyrics_content_hash,
)


class TestAlbumContextTracks(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_album_ctx.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_album_context_injection_and_hash_salting(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with get_db_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO tracks (id, file_path, file_name, title, artist, album, genre, year, status, preset_analyzed, preset_level, updated_at)
                VALUES (1, 'M:\\1.flac', '1.flac', 'Interludio del Muro', 'Banda X', 'El Muro', 'Progressive Rock', 1979, 'COMPLETED', 'DEEP', 2, ?);
                """,
                (now,),
            )
            save_track_lyrics_atomic(
                track_id=1,
                lyrics_status="found",
                source="lrclib",
                language="es",
                plain_lyrics="Una sola grieta en el ladrillo frío del recuerdo.",
                title="Interludio del Muro",
                artist="Banda X",
                db_path=self.db_path,
                conn=conn,
                auto_commit=False,
            )
            conn.commit()

        save_album_lyrics_llm_atomic(
            artist_norm="banda x",
            album_norm="el muro",
            artist_name="Banda X",
            album_name="El Muro",
            year=1979,
            genre="Progressive Rock",
            llm_model="google/gemma-4-12b-qat",
            macro_theme_id=9,
            secondary_macro_theme_id=13,
            sub_topics=["Aislamiento", "Construcción simbólica"],
            concept_summary="Un músico levanta un muro psicológico para protegerse del duelo.",
            narrative_arc="Del trauma infantil al colapso y apertura final.",
            emotional_progression="Contención → Claustrofobia → Catarsis",
            recurring_motifs=["ladrillos", "grieta", "silencio"],
            dominant_tone="claustrofóbico",
            album_valence=-0.65,
            cohesion_score=0.92,
            tracks_signature="sig_1",
            track_links=[{"track_id": 1, "track_order": 4, "role_in_album": "Bisagra metafórica entre actos"}],
            llm_status="analyzed",
            db_path=self.db_path,
        )

        ctx_map = fetch_album_context_map_for_tracks([1], db_path=self.db_path)
        self.assertIn(1, ctx_map)
        self.assertEqual(ctx_map[1]["album_name"], "El Muro")
        self.assertEqual(ctx_map[1]["role_in_album"], "Bisagra metafórica entre actos")

        tracks = fetch_tracks_for_lyrics_llm(limit=10, force=True, track_ids=[1], db_path=self.db_path)
        self.assertEqual(len(tracks), 1)
        self.assertIn("album_context", tracks[0])

        msgs_no_ctx = _build_extraction_messages(
            "Interludio del Muro", "Banda X", "Progressive Rock", tracks[0]["plain_lyrics"]
        )
        msgs_with_ctx = _build_extraction_messages(
            "Interludio del Muro",
            "Banda X",
            "Progressive Rock",
            tracks[0]["plain_lyrics"],
            album_context=tracks[0]["album_context"],
        )
        self.assertNotIn("CONTEXTO DEL ÁLBUM", msgs_no_ctx[1]["user"] if len(msgs_no_ctx) > 1 and "user" in msgs_no_ctx[1] else msgs_no_ctx[1]["content"])
        self.assertIn("CONTEXTO DEL ÁLBUM", msgs_with_ctx[1]["content"])
        self.assertIn("Bisagra metafórica entre actos", msgs_with_ctx[1]["content"])
        self.assertIn("REGLA DE CONTEXTO", msgs_with_ctx[1]["content"])

        h_plain = _lyrics_content_hash(tracks[0]["plain_lyrics"])
        h_ctx = _lyrics_content_hash(tracks[0]["plain_lyrics"], album_context=tracks[0]["album_context"])
        self.assertNotEqual(h_plain, h_ctx)


if __name__ == "__main__":
    unittest.main(verbosity=2)
