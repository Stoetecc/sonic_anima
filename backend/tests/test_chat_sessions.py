"""Tests para historial persistente multi-hilo del Chatbot IA (#57 / TASK-048)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import unittest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import (
    append_chat_message,
    create_chat_session,
    delete_chat_session,
    get_chat_session_detail,
    get_db_connection,
    init_db,
    list_chat_sessions,
    prune_old_chat_sessions,
    update_chat_session,
)


class TestChatSessions(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_chat.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_crud_and_cascade_trigger(self) -> None:
        s1 = create_chat_session("Canciones de lluvia y nostalgia", db_path=self.db_path)
        s2 = create_chat_session("Jazz nocturno con saxo", db_path=self.db_path)

        # Añadir mensajes a s1 con citas, reasoning y filtros
        append_chat_message(
            s1["id"],
            "user",
            "¿Qué canciones hablan de lluvia en otoño?",
            db_path=self.db_path,
        )
        append_chat_message(
            s1["id"],
            "assistant",
            "Aquí tienes dos temas destacados sobre lluvia y melancolía.",
            query_text="¿Qué canciones hablan de lluvia en otoño?",
            matched_tracks=[{"id": 101, "title": "Rainy Song", "artist": "Artist A"}],
            matched_track_ids=[101],
            detected_filters={"macro_theme": "Nostalgia y Melancolía"},
            retrieval_steps=["(E5) -> 12 resultados"],
            reasoning="Buscando estrofas sobre lluvia otoñal.",
            used_backend="ollama",
            used_model="google/gemma-4-12b-qat",
            latency_ms=1420.5,
            truncated=False,
            db_path=self.db_path,
        )

        # Búsqueda por contenido del mensaje
        found = list_chat_sessions(q="lluvia en otoño", db_path=self.db_path)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["id"], s1["id"])
        self.assertEqual(found[0]["turn_count"], 2)
        self.assertEqual(found[0]["last_model"], "google/gemma-4-12b-qat")

        # Detalle y deserialización JSON
        detail = get_chat_session_detail(s1["id"], db_path=self.db_path)
        self.assertIsNotNone(detail)
        assert detail is not None
        self.assertEqual(len(detail["messages"]), 2)
        asst = detail["messages"][1]
        self.assertEqual(asst["matched_track_ids"], [101])
        self.assertEqual(asst["matched_tracks"][0]["title"], "Rainy Song")
        self.assertEqual(asst["reasoning"], "Buscando estrofas sobre lluvia otoñal.")

        # Pin y orden (pinned DESC, updated_at DESC)
        updated = update_chat_session(s2["id"], title="Jazz nocturno favorito", pinned=True, db_path=self.db_path)
        self.assertIsNotNone(updated)
        ordered = list_chat_sessions(db_path=self.db_path)
        self.assertEqual(ordered[0]["id"], s2["id"])
        self.assertTrue(ordered[0]["pinned"])
        self.assertEqual(ordered[0]["title"], "Jazz nocturno favorito")

        # Borrado en cascada via trigger SQLite directo (sin depender de PRAGMA foreign_keys global)
        with get_db_connection(self.db_path) as conn:
            conn.execute("DELETE FROM chat_sessions WHERE id = ?;", (s1["id"],))
            conn.commit()
            leftover = conn.execute(
                "SELECT COUNT(*) AS c FROM chat_messages WHERE session_id = ?;",
                (s1["id"],),
            ).fetchone()["c"]
        self.assertEqual(int(leftover), 0)

        # delete_chat_session API
        self.assertTrue(delete_chat_session(s2["id"], db_path=self.db_path))
        self.assertFalse(delete_chat_session(s2["id"], db_path=self.db_path))

    def test_prune_respects_pinned_sessions(self) -> None:
        old_unpinned = create_chat_session("Vieja no fijada", db_path=self.db_path)
        old_pinned = create_chat_session("Vieja fijada", db_path=self.db_path)
        recent = create_chat_session("Reciente", db_path=self.db_path)

        append_chat_message(old_unpinned["id"], "user", "Hola viejo", db_path=self.db_path)
        append_chat_message(old_pinned["id"], "user", "Hola fijado", db_path=self.db_path)
        update_chat_session(old_pinned["id"], pinned=True, db_path=self.db_path)

        old_iso = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
        with get_db_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE id IN (?, ?);",
                (old_iso, old_unpinned["id"], old_pinned["id"]),
            )
            conn.commit()

        deleted = prune_old_chat_sessions(older_than_days=30, db_path=self.db_path)
        self.assertEqual(deleted, 1)

        remaining_ids = {s["id"] for s in list_chat_sessions(db_path=self.db_path)}
        self.assertNotIn(old_unpinned["id"], remaining_ids)
        self.assertIn(old_pinned["id"], remaining_ids)
        self.assertIn(recent["id"], remaining_ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
