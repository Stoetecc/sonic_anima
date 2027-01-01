"""Capa de persistencia SQLite en modo WAL (Write-Ahead Logging) para Checkpointing atómico."""

import calendar
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Set, Tuple, TypeVar, Union
import numpy as np

from config import DB_PATH, SUPPORTED_EXTENSIONS

_COMBINING_MARKS_TABLE: Dict[int, None] = {
    c: None for c in range(sys.maxunicode + 1) if unicodedata.combining(chr(c))
}


def compute_partial_hash(file_path: Union[str, Path]) -> str:
    """
    Calcula un hash parcial ultra-rápido (<0.2 ms) de 128 bits (BLAKE2b) basado en:
    - Primeros 64 KB del archivo
    - Últimos 64 KB del archivo (o todo el archivo si <= 128 KB)
    - Tamaño del archivo en bytes
    Permite identificar canciones de forma inmutable ante renombrados o movimientos de carpetas (TASK-001).
    """
    try:
        p = Path(file_path)
        sz = p.stat().st_size
        if sz == 0:
            return ""

        chunk_size = 64 * 1024  # 64 KB
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(sz.to_bytes(8, byteorder="little"))

        with open(p, "rb") as f:
            if sz <= chunk_size * 2:
                hasher.update(f.read())
            else:
                hasher.update(f.read(chunk_size))
                f.seek(sz - chunk_size)
                hasher.update(f.read(chunk_size))
        return hasher.hexdigest()
    except Exception:
        return ""


_T = TypeVar("_T")
_DB_WRITE_LOCK = threading.RLock()


def _is_sqlite_lock_error(exc: BaseException) -> bool:
    """Detecta errores transitorios de contención/bloqueo en SQLite."""
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _run_db_write_with_retry(
    fn: Callable[[], _T],
    max_retries: int = 3,
    base_delay: float = 0.15,
) -> _T:
    """Serializa escrituras en el proceso actual y reintenta bloqueos transitorios con backoff."""
    for attempt in range(max_retries + 1):
        try:
            with _DB_WRITE_LOCK:
                return fn()
        except sqlite3.OperationalError as exc:
            if not _is_sqlite_lock_error(exc) or attempt >= max_retries:
                raise
            time.sleep(base_delay * (2 ** attempt) + random.uniform(0.0, 0.08))
    raise RuntimeError("Unreachable retry loop")


@contextmanager
def get_db_connection(db_path: Path = DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    """Proporciona una conexión SQLite concurrente con modo WAL y timeout holgado."""
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=15000;")
        conn.execute("PRAGMA cache_size=-32768;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA mmap_size=1073741824;")
        yield conn
    finally:
        conn.close()


def get_db_file_stamp(db_path: Path = DB_PATH) -> Tuple[int, int, int, int]:
    """Devuelve una huella ligera (mtime_ns, size) del archivo DB y su -wal sin leer páginas SQLite."""
    try:
        st_db = os.stat(db_path)
        db_m, db_s = int(st_db.st_mtime_ns), int(st_db.st_size)
    except OSError:
        db_m, db_s = 0, 0
    wal_path = db_path.with_name(db_path.name + "-wal")
    try:
        st_wal = os.stat(wal_path)
        wal_m, wal_s = int(st_wal.st_mtime_ns), int(st_wal.st_size)
    except OSError:
        wal_m, wal_s = 0, 0
    return (db_m, db_s, wal_m, wal_s)


def init_db(db_path: Path = DB_PATH) -> None:
    """Inicializa el esquema de la base de datos SQLite si no existe."""
    with get_db_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tracks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL UNIQUE,
                file_name TEXT NOT NULL,
                folder_root TEXT,
                title TEXT DEFAULT '',
                artist TEXT DEFAULT '',
                album TEXT DEFAULT '',
                genre TEXT DEFAULT '',
                year INTEGER,
                disc_number INTEGER DEFAULT NULL,
                track_number INTEGER DEFAULT NULL,
                format TEXT DEFAULT '',
                bitrate_kbps INTEGER,
                sample_rate INTEGER,
                bit_depth INTEGER,
                channels INTEGER,
                file_size_bytes INTEGER DEFAULT 0,
                file_added_at TEXT DEFAULT NULL,
                partial_hash TEXT DEFAULT '',
                camelot_code TEXT DEFAULT '',
                musical_key TEXT DEFAULT '',
                is_live INTEGER DEFAULT 0,
                is_instrumental INTEGER DEFAULT 0,
                user_play_count INTEGER DEFAULT 0,
                last_played_at TEXT DEFAULT NULL,
                user_rating REAL DEFAULT 0.0,
                plex_view_count INTEGER DEFAULT 0,
                plex_last_viewed_at TEXT DEFAULT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                preset_analyzed TEXT NOT NULL DEFAULT 'NONE',
                preset_level INTEGER NOT NULL DEFAULT 0,
                scalar_metrics_json TEXT DEFAULT '{}',
                stats_metrics_json TEXT DEFAULT '{}',
                deep_embedding_blob BLOB,
                mert_embedding_blob BLOB,
                deep_embedding_json TEXT DEFAULT NULL,
                mert_embedding_json TEXT DEFAULT NULL,
                external_metadata_json TEXT DEFAULT '{}',
                error_message TEXT,
                analyzed_at TEXT,
                updated_at TEXT NOT NULL
            );
            """
        )
        # Migración incremental segura: asegurar nuevas columnas si la tabla ya existía
        cursor = conn.execute("PRAGMA table_info(tracks);")
        existing_cols = {row["name"] for row in cursor.fetchall()}
        
        columns_to_ensure = {
            "partial_hash": "TEXT DEFAULT ''",
            "camelot_code": "TEXT DEFAULT ''",
            "musical_key": "TEXT DEFAULT ''",
            "is_live": "INTEGER DEFAULT 0",
            "is_instrumental": "INTEGER DEFAULT 0",
            "user_play_count": "INTEGER DEFAULT 0",
            "last_played_at": "TEXT DEFAULT NULL",
            "user_rating": "REAL DEFAULT 0.0",
            "plex_view_count": "INTEGER DEFAULT 0",
            "plex_last_viewed_at": "TEXT DEFAULT NULL",
            "deep_embedding_blob": "BLOB",
            "mert_embedding_blob": "BLOB",
            "mert_embedding_json": "TEXT DEFAULT '[]'",
            "disc_number": "INTEGER DEFAULT NULL",
            "track_number": "INTEGER DEFAULT NULL",
            "file_added_at": "TEXT DEFAULT NULL",
            "macro_genre_id": "INTEGER DEFAULT 0",
            "macro_genre": "TEXT DEFAULT ''",
            "clean_subgenres_json": "TEXT DEFAULT '[]'",
            "traza_track_id": "INTEGER DEFAULT NULL",
        }
        for col_name, col_def in columns_to_ensure.items():
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE tracks ADD COLUMN {col_name} {col_def};")

        # Limpieza definitiva de legado Last.fm Loved Tracks (TASK-039)
        conn.execute("DROP INDEX IF EXISTS idx_tracks_is_loved;")
        conn.execute("DROP TABLE IF EXISTS user_loved_tracks;")
        if "is_loved" in existing_cols:
            try:
                conn.execute("ALTER TABLE tracks DROP COLUMN is_loved;")
            except sqlite3.OperationalError:
                pass

        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_status ON tracks(status);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_status_sig ON tracks(status, preset_level, analyzed_at);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_status_preset ON tracks(status, preset_analyzed);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_preset_level ON tracks(preset_level);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_folder_root ON tracks(folder_root);")
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_tracks_file_path_nocase ON tracks (file_path COLLATE NOCASE);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_folder_root_nocase ON tracks (folder_root COLLATE NOCASE);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_partial_hash ON tracks (partial_hash);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_camelot ON tracks (camelot_code);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_is_live ON tracks (is_live);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_is_instrumental ON tracks (is_instrumental);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_user_rating ON tracks (user_rating);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_user_play_count ON tracks (user_play_count);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_file_added_at ON tracks (file_added_at);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_macro_genre_id ON tracks (macro_genre_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_traza_id ON tracks (traza_track_id);")
        all_track_cols = existing_cols | set(columns_to_ensure.keys())
        if {
            "status",
            "is_instrumental",
            "user_play_count",
            "user_rating",
            "last_played_at",
            "year",
            "artist",
            "album",
            "title",
        }.issubset(all_track_cols):
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tracks_lyrics_cover ON tracks(
                    status, id, is_instrumental, user_play_count, user_rating,
                    last_played_at, year, artist, album, title
                );
                """
            )
        if {"status", "external_metadata_json", "genre", "year"}.issubset(all_track_cols):
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tracks_enrichment_cover ON tracks(
                    status,
                    instr(COALESCE(external_metadata_json, ''), '"status": "ENRICHED"'),
                    genre,
                    year
                );
                """
            )

        # Tabla para historial de reproducciones de Last.fm (TASK-016 / TASK-017)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_scrobbles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                track_id INTEGER REFERENCES tracks(id) ON DELETE SET NULL,
                artist TEXT NOT NULL,
                track_title TEXT NOT NULL,
                album TEXT DEFAULT '',
                timestamp_epoch INTEGER NOT NULL,
                timestamp_iso TEXT NOT NULL,
                traza_scrobble_id INTEGER DEFAULT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        sc_cols = {str(r["name"]).lower() for r in conn.execute("PRAGMA table_info(user_scrobbles);").fetchall()}
        if "traza_scrobble_id" not in sc_cols:
            conn.execute("ALTER TABLE user_scrobbles ADD COLUMN traza_scrobble_id INTEGER DEFAULT NULL;")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_scrobbles_epoch ON user_scrobbles(timestamp_epoch);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_scrobbles_track_id ON user_scrobbles(track_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_scrobbles_traza_id ON user_scrobbles(traza_scrobble_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_scrobbles_artist_title ON user_scrobbles(artist COLLATE NOCASE, track_title COLLATE NOCASE);")
        has_scrobble_uniq = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_scrobbles_unique_event';"
        ).fetchone()
        if not has_scrobble_uniq:
            conn.execute(
                """
                DELETE FROM user_scrobbles
                WHERE id NOT IN (
                    SELECT MIN(id)
                    FROM user_scrobbles
                    GROUP BY timestamp_epoch, LOWER(artist), LOWER(track_title)
                );
                """
            )
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_scrobbles_unique_event
            ON user_scrobbles(timestamp_epoch, artist COLLATE NOCASE, track_title COLLATE NOCASE);
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_scrobbles_summary_cover ON user_scrobbles(track_id, timestamp_iso);"
        )

        # Tabla para valoraciones por estrellas importadas desde Plex Media Server (TASK-039)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_plex_ratings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                track_id INTEGER REFERENCES tracks(id) ON DELETE SET NULL,
                plex_key TEXT NOT NULL UNIQUE,
                file_path TEXT DEFAULT '',
                file_path_norm TEXT DEFAULT '',
                artist TEXT DEFAULT '',
                album TEXT DEFAULT '',
                track_title TEXT DEFAULT '',
                user_rating REAL DEFAULT 0.0,
                view_count INTEGER DEFAULT 0,
                last_viewed_at TEXT DEFAULT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_plex_ratings_track_id ON user_plex_ratings(track_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_plex_ratings_rating ON user_plex_ratings(user_rating);")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        # Tablas IPC para comunicación multiproceso
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ipc_telemetry (
                channel TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                worker_pid INTEGER DEFAULT 0,
                updated_at REAL NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ipc_commands (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                command TEXT NOT NULL,
                params_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                worker_pid INTEGER DEFAULT 0,
                result_json TEXT DEFAULT NULL,
                error_message TEXT DEFAULT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ipc_commands_status ON ipc_commands(status);")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS track_artwork_cache (
                track_id INTEGER PRIMARY KEY,
                status TEXT NOT NULL,
                art_hash TEXT DEFAULT '',
                file_size_bytes INTEGER DEFAULT 0,
                file_mtime REAL DEFAULT 0.0,
                width_sm INTEGER DEFAULT 0,
                height_sm INTEGER DEFAULT 0,
                width_md INTEGER DEFAULT 0,
                height_md INTEGER DEFAULT 0,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_track_artwork_status ON track_artwork_cache(status);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_track_artwork_hash ON track_artwork_cache(art_hash);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_track_artwork_cover ON track_artwork_cache(track_id, status, art_hash);")
        _init_lyrics_tables(conn)
        _init_recommendations_tables(conn)
        _init_genre_taxonomy_tables(conn)
        from db.migrations import SCHEMA_USER_VERSION, get_schema_user_version, set_schema_user_version
        if get_schema_user_version(conn) < SCHEMA_USER_VERSION:
            set_schema_user_version(conn, SCHEMA_USER_VERSION)
        conn.commit()


CANONICAL_LYRIC_MACRO_THEMES: List[Dict[str, Any]] = [
    {
        "id": 1,
        "slug": "love_romance",
        "name": "Amor y Romance",
        "color_hex": "#ff5c93",
        "description": "Amor romántico, pasión, deseo, devoción, ternura y conexión afectiva.",
    },
    {
        "id": 2,
        "slug": "heartbreak_loss",
        "name": "Desamor y Ruptura",
        "color_hex": "#6366f1",
        "description": "Ruptura sentimental, tristeza amorosa, desengaño, nostalgia de pareja y soledad tras el adiós.",
    },
    {
        "id": 3,
        "slug": "rebellion_protest",
        "name": "Rebeldía y Crítica Social",
        "color_hex": "#ef4444",
        "description": "Protesta política, injusticia social, desafío al poder, anticapitalismo y resistencia colectiva.",
    },
    {
        "id": 4,
        "slug": "party_hedonism",
        "name": "Fiesta y Hedonismo",
        "color_hex": "#f59e0b",
        "description": "Baile, vida nocturna, club, celebración, seducción festiva y euforia colectiva.",
    },
    {
        "id": 5,
        "slug": "introspection_identity",
        "name": "Introspección e Identidad",
        "color_hex": "#14b8a6",
        "description": "Autoconocimiento, reflexión serena, madurez, paso del tiempo, memoria e identidad personal.",
    },
    {
        "id": 6,
        "slug": "ambition_hustle",
        "name": "Ambición y Superación",
        "color_hex": "#eab308",
        "description": "Éxito, esfuerzo, dinero, estatus, orgullo, resiliencia y triunfo frente a la adversidad.",
    },
    {
        "id": 7,
        "slug": "nature_cosmos",
        "name": "Naturaleza y Cosmos",
        "color_hex": "#22c55e",
        "description": "Paisajes naturales, mar, estaciones, lluvia, cielo, estrellas y contemplación del universo.",
    },
    {
        "id": 8,
        "slug": "spirituality_faith",
        "name": "Espiritualidad y Fe",
        "color_hex": "#a855f7",
        "description": "Trascendencia, religión, redención, alma, destino, oración y misticismo luminoso.",
    },
    {
        "id": 9,
        "slug": "darkness_struggle",
        "name": "Salud Mental y Trauma",
        "color_hex": "#94a3b8",
        "description": "Depresión, ansiedad, paranoia, trauma psicológico, vulnerabilidad psíquica, insomnio y desasosiego emocional.",
    },
    {
        "id": 10,
        "slug": "friendship_youth",
        "name": "Amistad y Juventud",
        "color_hex": "#38bdf8",
        "description": "Camaradería, verano, recuerdos juveniles, lealtad, hermandad y complicidad.",
    },
    {
        "id": 11,
        "slug": "storytelling_ballad",
        "name": "Narrativa y Crónica",
        "color_hex": "#fb923c",
        "description": "Relatos de personajes en tercera persona, crónicas cotidianas o folclóricas y escenas cinematográficas.",
    },
    {
        "id": 12,
        "slug": "freedom_escape",
        "name": "Libertad y Evasión",
        "color_hex": "#ec4899",
        "description": "Huida, viaje, carretera, romper ataduras, sueños y búsqueda de nuevos horizontes.",
    },
    {
        "id": 13,
        "slug": "existential_nihilism",
        "name": "Existencialismo y Nihilismo",
        "color_hex": "#06b6d4",
        "description": "Vacío de sentido, absurdo, alienación moderna, pesimismo filosófico, insignificancia cósmica y condición humana.",
    },
    {
        "id": 14,
        "slug": "violence_war_rage",
        "name": "Ira, Violencia y Guerra",
        "color_hex": "#dc2626",
        "description": "Furia, agresividad, brutalidad, campos de batalla, venganza, destrucción, odio y confrontación extrema.",
    },
    {
        "id": 15,
        "slug": "death_grief_mortality",
        "name": "Muerte, Duelo y Tragedia",
        "color_hex": "#7c3aed",
        "description": "Mortalidad, finitud, luto por seres queridos, enfermedad, despedida definitiva y tragedia vital.",
    },
    {
        "id": 16,
        "slug": "addiction_self_destruction",
        "name": "Adicciones y Autodestrucción",
        "color_hex": "#84cc16",
        "description": "Dependencia de drogas o alcohol, sobredosis, espiral autodestructiva, recaída y refugio en sustancias.",
    },
    {
        "id": 17,
        "slug": "betrayal_toxic_relations",
        "name": "Traición y Relaciones Tóxicas",
        "color_hex": "#f43f5e",
        "description": "Mentiras, manipulación, abuso emocional, hipocresía, rencor, falsos amigos y vínculos destructivos.",
    },
    {
        "id": 18,
        "slug": "occult_scifi_mythology",
        "name": "Ocultismo, Fantasía y Ciencia Ficción",
        "color_hex": "#c026d3",
        "description": "Demonios, rituales, terror, mitología épica, mundos distópicos, batallas cósmicas y ficción especulativa.",
    },
    {
        "id": 19,
        "slug": "street_crime_survival",
        "name": "Calle, Crimen y Supervivencia",
        "color_hex": "#d97706",
        "description": "Vida de barrio, marginalidad, delito, narcotráfico, códigos callejeros y supervivencia urbana.",
    },
]

_FTS5_AVAILABLE: bool = True


def _init_lyrics_tables(conn: sqlite3.Connection) -> None:
    """Inicializa las tablas de letras, macro-temas, sub-temas y búsqueda FTS5."""
    global _FTS5_AVAILABLE
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lyric_macro_themes (
            id INTEGER PRIMARY KEY,
            slug TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            description TEXT NOT NULL,
            color_hex TEXT NOT NULL,
            track_count INTEGER DEFAULT 0
        );
        """
    )
    for theme in CANONICAL_LYRIC_MACRO_THEMES:
        conn.execute(
            """
            INSERT INTO lyric_macro_themes (id, slug, name, description, color_hex, track_count)
            VALUES (?, ?, ?, ?, ?, 0)
            ON CONFLICT(id) DO UPDATE SET
                slug = excluded.slug,
                name = excluded.name,
                description = excluded.description,
                color_hex = excluded.color_hex;
            """,
            (theme["id"], theme["slug"], theme["name"], theme["description"], theme["color_hex"]),
        )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS track_lyrics (
            track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
            lyrics_status TEXT NOT NULL DEFAULT 'pending',
            source TEXT DEFAULT '',
            language TEXT DEFAULT '',
            is_synced INTEGER DEFAULT 0,
            plain_lyrics TEXT DEFAULT '',
            synced_lrc TEXT DEFAULT '',
            lyric_line_count INTEGER DEFAULT 0,
            fetched_at TEXT,
            llm_status TEXT NOT NULL DEFAULT 'pending',
            llm_model TEXT DEFAULT '',
            macro_theme_id INTEGER REFERENCES lyric_macro_themes(id),
            sub_topics_json TEXT DEFAULT '[]',
            summary TEXT DEFAULT '',
            emotional_tone TEXT DEFAULT '',
            lyric_valence REAL,
            poetic_density REAL,
            key_quote TEXT DEFAULT '',
            lyric_embedding_blob BLOB,
            lyric_chunks_json TEXT DEFAULT '[]',
            lyric_chunks_embedding_blob BLOB,
            llm_analyzed_at TEXT,
            error_message TEXT DEFAULT ''
        );
        """
    )
    existing_tl_cols = {
        str(r[1]).lower()
        for r in conn.execute("PRAGMA table_info(track_lyrics);").fetchall()
    }
    if "lyric_chunks_json" not in existing_tl_cols:
        conn.execute("ALTER TABLE track_lyrics ADD COLUMN lyric_chunks_json TEXT DEFAULT '[]';")
    if "lyric_chunks_embedding_blob" not in existing_tl_cols:
        conn.execute("ALTER TABLE track_lyrics ADD COLUMN lyric_chunks_embedding_blob BLOB;")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_track_lyrics_status ON track_lyrics(lyrics_status);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_track_lyrics_llm_status ON track_lyrics(llm_status);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_track_lyrics_macro_theme ON track_lyrics(macro_theme_id);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_track_lyrics_llm_macro ON track_lyrics(llm_status, macro_theme_id);")
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_track_lyrics_sig ON track_lyrics(
            llm_status, fetched_at, llm_analyzed_at
        );
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_track_lyrics_cover ON track_lyrics(
            track_id, lyrics_status, is_synced, llm_status, macro_theme_id,
            source, language, lyric_valence, poetic_density, lyric_line_count
        );
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lyric_topics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            normalized_name TEXT NOT NULL,
            macro_theme_id INTEGER REFERENCES lyric_macro_themes(id),
            description TEXT DEFAULT '',
            keywords_json TEXT DEFAULT '[]',
            centroid_embedding_blob BLOB,
            track_count INTEGER DEFAULT 0,
            created_at TEXT
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lyric_topics_macro ON lyric_topics(macro_theme_id);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lyric_topics_count ON lyric_topics(track_count DESC, id ASC);")
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_lyric_topics_macro_count ON lyric_topics(
            macro_theme_id, track_count DESC, id ASC, name
        );
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS track_lyric_topics (
            track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
            topic_id INTEGER NOT NULL REFERENCES lyric_topics(id) ON DELETE CASCADE,
            confidence REAL DEFAULT 1.0,
            PRIMARY KEY (track_id, topic_id)
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_track_lyric_topics_topic ON track_lyric_topics(topic_id);")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lyric_albums (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            artist_norm TEXT NOT NULL,
            album_norm TEXT NOT NULL,
            artist_name TEXT NOT NULL DEFAULT '',
            album_name TEXT NOT NULL DEFAULT '',
            year INTEGER,
            genre TEXT DEFAULT '',
            llm_status TEXT NOT NULL DEFAULT 'pending',
            llm_model TEXT DEFAULT '',
            macro_theme_id INTEGER REFERENCES lyric_macro_themes(id),
            secondary_macro_theme_id INTEGER REFERENCES lyric_macro_themes(id),
            sub_topics_json TEXT DEFAULT '[]',
            concept_summary TEXT DEFAULT '',
            narrative_arc TEXT DEFAULT '',
            narrative_type TEXT DEFAULT 'thematic_cycle',
            full_story TEXT DEFAULT '',
            story_acts_json TEXT DEFAULT '[]',
            emotional_progression TEXT DEFAULT '',
            recurring_motifs_json TEXT DEFAULT '[]',
            dominant_tone TEXT DEFAULT '',
            album_valence REAL,
            cohesion_score REAL,
            track_count INTEGER DEFAULT 0,
            tracks_signature TEXT DEFAULT '',
            album_embedding_blob BLOB,
            llm_analyzed_at TEXT,
            error_message TEXT DEFAULT '',
            UNIQUE(artist_norm, album_norm)
        );
        """
    )
    existing_la_cols = {
        str(r["name"]) for r in conn.execute("PRAGMA table_info(lyric_albums);").fetchall()
    }
    if "narrative_type" not in existing_la_cols:
        conn.execute("ALTER TABLE lyric_albums ADD COLUMN narrative_type TEXT DEFAULT 'thematic_cycle';")
    if "full_story" not in existing_la_cols:
        conn.execute("ALTER TABLE lyric_albums ADD COLUMN full_story TEXT DEFAULT '';")
    if "story_acts_json" not in existing_la_cols:
        conn.execute("ALTER TABLE lyric_albums ADD COLUMN story_acts_json TEXT DEFAULT '[]';")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lyric_albums_status ON lyric_albums(llm_status);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lyric_albums_status_sig ON lyric_albums(llm_status, llm_analyzed_at);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lyric_albums_macro ON lyric_albums(macro_theme_id);")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS album_lyric_tracks (
            album_id INTEGER NOT NULL REFERENCES lyric_albums(id) ON DELETE CASCADE,
            track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
            track_order INTEGER DEFAULT 0,
            role_in_album TEXT DEFAULT '',
            PRIMARY KEY (album_id, track_id)
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_album_lyric_tracks_track ON album_lyric_tracks(track_id);")

    try:
        fts_cols = [
            str(r[1]).lower()
            for r in conn.execute("PRAGMA table_info(track_lyrics_fts);").fetchall()
        ]
        needs_album_migration = bool(fts_cols) and ("album" not in fts_cols)
        if needs_album_migration:
            conn.execute("DROP TABLE IF EXISTS track_lyrics_fts;")
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS track_lyrics_fts USING fts5(
                track_id UNINDEXED,
                title,
                artist,
                album,
                plain_lyrics,
                summary,
                sub_topics,
                key_quote,
                tokenize='unicode61 remove_diacritics 2'
            );
            """
        )
        if needs_album_migration:
            conn.execute(
                """
                INSERT INTO track_lyrics_fts (
                    track_id, title, artist, album, plain_lyrics, summary, sub_topics, key_quote
                )
                SELECT
                    t.id,
                    COALESCE(t.title, ''),
                    COALESCE(t.artist, ''),
                    COALESCE(t.album, ''),
                    COALESCE(tl.plain_lyrics, ''),
                    COALESCE(tl.summary, ''),
                    REPLACE(REPLACE(REPLACE(COALESCE(tl.sub_topics_json, ''), '["', ''), '"]', ''), '","', ' | '),
                    COALESCE(tl.key_quote, '')
                FROM tracks t
                INNER JOIN track_lyrics tl ON tl.track_id = t.id
                WHERE COALESCE(tl.plain_lyrics, '') != ''
                   OR COALESCE(tl.summary, '') != ''
                   OR COALESCE(tl.sub_topics_json, '[]') NOT IN ('', '[]')
                   OR COALESCE(tl.key_quote, '') != '';
                """
            )
        _FTS5_AVAILABLE = True
    except sqlite3.OperationalError:
        try:
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS track_lyrics_fts USING fts5(
                    track_id UNINDEXED,
                    title,
                    artist,
                    album,
                    plain_lyrics,
                    summary,
                    sub_topics,
                    key_quote
                );
                """
            )
            _FTS5_AVAILABLE = True
        except sqlite3.OperationalError:
            _FTS5_AVAILABLE = False

    # Tablas de historial persistente multi-hilo del Chatbot IA (TASK-048 / #57)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            pinned INTEGER NOT NULL DEFAULT 0,
            turn_count INTEGER NOT NULL DEFAULT 0,
            last_model TEXT DEFAULT ''
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_chat_sessions_pinned_updated ON chat_sessions(pinned DESC, updated_at DESC);"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            query_text TEXT DEFAULT '',
            matched_tracks_json TEXT DEFAULT '[]',
            matched_track_ids_json TEXT DEFAULT '[]',
            detected_filters_json TEXT DEFAULT '{}',
            retrieval_steps_json TEXT DEFAULT '[]',
            reasoning TEXT DEFAULT '',
            used_backend TEXT DEFAULT '',
            used_model TEXT DEFAULT '',
            latency_ms REAL DEFAULT 0.0,
            truncated INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_chat_messages_session_created ON chat_messages(session_id, created_at ASC);"
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS trg_chat_sessions_cascade_delete
        AFTER DELETE ON chat_sessions
        BEGIN
            DELETE FROM chat_messages WHERE session_id = OLD.id;
        END;
        """
    )



from db.chat_repo import (  # noqa: E402,F401
    _derive_chat_session_title,
    _row_to_chat_message_dict,
    _row_to_chat_session_dict,
    append_chat_message,
    create_chat_session,
    delete_chat_session,
    get_chat_session_detail,
    list_chat_sessions,
    prune_old_chat_sessions,
    update_chat_session,
)

def _init_recommendations_tables(conn: sqlite3.Connection) -> None:
    """Inicializa las tablas de grafo colaborativo Last.fm, caché de previews oficiales y Wishlist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lastfm_similar_artists (
            seed_artist_norm TEXT NOT NULL,
            seed_artist TEXT NOT NULL DEFAULT '',
            similar_artist_norm TEXT NOT NULL,
            similar_artist TEXT NOT NULL,
            match_score REAL NOT NULL DEFAULT 0.0,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (seed_artist_norm, similar_artist_norm)
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lfm_sim_artists_target ON lastfm_similar_artists(similar_artist_norm);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lfm_sim_artists_fetched ON lastfm_similar_artists(seed_artist_norm, fetched_at);")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lastfm_similar_tracks (
            seed_artist_norm TEXT NOT NULL,
            seed_title_norm TEXT NOT NULL,
            seed_artist TEXT NOT NULL DEFAULT '',
            seed_title TEXT NOT NULL DEFAULT '',
            similar_artist_norm TEXT NOT NULL,
            similar_title_norm TEXT NOT NULL,
            similar_artist TEXT NOT NULL,
            similar_title TEXT NOT NULL,
            match_score REAL NOT NULL DEFAULT 0.0,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (seed_artist_norm, seed_title_norm, similar_artist_norm, similar_title_norm)
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lfm_sim_tracks_target ON lastfm_similar_tracks(similar_artist_norm, similar_title_norm);")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lastfm_artist_top_releases (
            artist_norm TEXT NOT NULL,
            artist_name TEXT NOT NULL DEFAULT '',
            album_norm TEXT NOT NULL,
            album_name TEXT NOT NULL,
            playcount INTEGER DEFAULT 0,
            rank INTEGER DEFAULT 0,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (artist_norm, album_norm)
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lfm_top_releases_artist ON lastfm_artist_top_releases(artist_norm, rank ASC);")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lastfm_artist_top_tracks (
            artist_norm TEXT NOT NULL,
            artist_name TEXT NOT NULL DEFAULT '',
            title_norm TEXT NOT NULL,
            title_name TEXT NOT NULL,
            playcount INTEGER DEFAULT 0,
            listeners INTEGER DEFAULT 0,
            rank INTEGER DEFAULT 0,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (artist_norm, title_norm)
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lfm_top_tracks_artist ON lastfm_artist_top_tracks(artist_norm, rank ASC);")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lastfm_station_recommendations (
            station_type TEXT NOT NULL DEFAULT 'recommended',
            artist_norm TEXT NOT NULL,
            title_norm TEXT NOT NULL,
            artist TEXT NOT NULL,
            title TEXT NOT NULL,
            duration_sec INTEGER DEFAULT 0,
            seen_count INTEGER DEFAULT 1,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (station_type, artist_norm, title_norm)
        );
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS external_preview_cache (
            cache_key TEXT PRIMARY KEY,
            entity_type TEXT NOT NULL,
            artist TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT '',
            album TEXT NOT NULL DEFAULT '',
            preview_url TEXT DEFAULT '',
            cover_url TEXT DEFAULT '',
            duration_sec INTEGER DEFAULT 0,
            release_year INTEGER DEFAULT NULL,
            source TEXT DEFAULT '',
            tracklist_json TEXT DEFAULT '[]',
            external_links_json TEXT DEFAULT '{}',
            fetched_at TEXT NOT NULL
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ext_preview_fetched ON external_preview_cache(fetched_at);")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS recommendation_feedback (
            entity_key TEXT PRIMARY KEY,
            entity_type TEXT NOT NULL,
            status TEXT NOT NULL,
            artist TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT '',
            album TEXT NOT NULL DEFAULT '',
            cover_url TEXT DEFAULT '',
            local_track_id INTEGER DEFAULT NULL,
            notes TEXT DEFAULT '',
            reason_summary TEXT DEFAULT '',
            external_links_json TEXT DEFAULT '{}',
            snoozed_until TEXT DEFAULT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_rec_feedback_status ON recommendation_feedback(status, updated_at DESC);")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS artist_recent_releases (
            artist_norm TEXT NOT NULL,
            artist_name TEXT NOT NULL DEFAULT '',
            release_norm TEXT NOT NULL,
            release_title TEXT NOT NULL,
            release_date TEXT NOT NULL,
            record_type TEXT NOT NULL DEFAULT 'album',
            cover_url TEXT NOT NULL DEFAULT '',
            preview_url TEXT NOT NULL DEFAULT '',
            track_count INTEGER NOT NULL DEFAULT 0,
            fans INTEGER NOT NULL DEFAULT 0,
            source TEXT NOT NULL DEFAULT 'deezer',
            external_url TEXT NOT NULL DEFAULT '',
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (artist_norm, release_norm)
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_recent_releases_date ON artist_recent_releases(release_date DESC);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_recent_releases_artist ON artist_recent_releases(artist_norm, release_date DESC);")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS artist_releases_sync_state (
            artist_norm TEXT PRIMARY KEY,
            artist_name TEXT NOT NULL DEFAULT '',
            last_checked_at TEXT NOT NULL
        );
        """
    )


CANONICAL_MACRO_GENRES: List[Dict[str, Any]] = [
    {
        "id": 1,
        "slug": "metal",
        "name": "Metal",
        "color_hex": "#ef4444",
        "description": "Heavy metal, thrash, death, black, doom, progressive metal, metalcore, nu metal y djent.",
    },
    {
        "id": 2,
        "slug": "rock",
        "name": "Rock",
        "color_hex": "#f97316",
        "description": "Classic rock, hard rock, rock progresivo, psicodélico, blues rock, grunge y AOR.",
    },
    {
        "id": 3,
        "slug": "pop",
        "name": "Pop",
        "color_hex": "#ec4899",
        "description": "Pop comercial, synth-pop, dream pop, electropop, art pop, K-Pop y J-Pop.",
    },
    {
        "id": 4,
        "slug": "electronica",
        "name": "Electrónica",
        "color_hex": "#06b6d4",
        "description": "Techno, house, drum & bass, trance, IDM, synthwave, electro, dubstep y breakbeat.",
    },
    {
        "id": 5,
        "slug": "hip_hop_rap",
        "name": "Hip-Hop & Rap",
        "color_hex": "#eab308",
        "description": "Hip-hop clásico, boom bap, trap, rap alternativo, abstract hip-hop y grime.",
    },
    {
        "id": 6,
        "slug": "rnb_soul",
        "name": "R&B & Soul",
        "color_hex": "#a855f7",
        "description": "R&B contemporáneo, neo-soul, motown, soul clásico y gospel.",
    },
    {
        "id": 7,
        "slug": "jazz",
        "name": "Jazz",
        "color_hex": "#3b82f6",
        "description": "Bebop, modal jazz, jazz fusión, nu-jazz, cool jazz, big band y jazz contemporáneo.",
    },
    {
        "id": 8,
        "slug": "blues",
        "name": "Blues",
        "color_hex": "#6366f1",
        "description": "Delta blues, Chicago blues, electric blues y rhythm & blues tradicional.",
    },
    {
        "id": 9,
        "slug": "folk_acustico",
        "name": "Folk & Acústico",
        "color_hex": "#10b981",
        "description": "Folk, indie folk, americana, country, bluegrass, cantautor y música acústica.",
    },
    {
        "id": 10,
        "slug": "clasica_orquestal",
        "name": "Clásica & Orquestal",
        "color_hex": "#e2e8f0",
        "description": "Música clásica, sinfónica, cámara, ópera, barroco, romanticismo y piano neoclásico.",
    },
    {
        "id": 11,
        "slug": "bandas_sonoras_ost",
        "name": "Bandas Sonoras & OST",
        "color_hex": "#14b8a6",
        "description": "Cine, videojuegos (VGM), anime OST, musicales y partituras cinematográficas.",
    },
    {
        "id": 12,
        "slug": "ambient_experimental",
        "name": "Ambient & Experimental",
        "color_hex": "#64748b",
        "description": "Ambient, dark ambient, drone, noise, vanguardia, industrial experimental y post-industrial.",
    },
    {
        "id": 13,
        "slug": "punk_hardcore",
        "name": "Punk & Hardcore",
        "color_hex": "#f43f5e",
        "description": "Punk rock, hardcore punk, post-hardcore, pop punk, crust, emo y ska punk.",
    },
    {
        "id": 14,
        "slug": "indie_alternativo",
        "name": "Indie & Alternativo",
        "color_hex": "#84cc16",
        "description": "Indie rock, rock alternativo, shoegaze, post-punk, post-rock, math rock y britpop.",
    },
    {
        "id": 15,
        "slug": "latino_world",
        "name": "Latino & World",
        "color_hex": "#f59e0b",
        "description": "Flamenco, salsa, bossa nova, tango, afrobeat, celtic, música tradicional y fusión global.",
    },
    {
        "id": 16,
        "slug": "funk_disco_reggae",
        "name": "Funk, Disco & Reggae",
        "color_hex": "#22c55e",
        "description": "Funk, P-Funk, disco, nu-disco, reggae, dub, ska y dancehall.",
    },
]

MACRO_GENRE_BY_ID: Dict[int, Dict[str, Any]] = {
    int(g["id"]): g for g in CANONICAL_MACRO_GENRES
}
MACRO_GENRE_BY_NORM_NAME: Dict[str, Dict[str, Any]] = {
    str(g["name"]).strip().lower(): g for g in CANONICAL_MACRO_GENRES
}


def _init_genre_taxonomy_tables(conn: sqlite3.Connection) -> None:
    """Inicializa la tabla de taxonomía jerárquica de géneros evaluada por álbum/artista."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS album_genre_taxonomy (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            album_group_key TEXT UNIQUE NOT NULL,
            artist TEXT NOT NULL,
            album TEXT NOT NULL,
            raw_genres_json TEXT DEFAULT '[]',
            macro_genre_id INTEGER NOT NULL DEFAULT 0,
            macro_genre TEXT NOT NULL DEFAULT '',
            clean_subgenres_json TEXT DEFAULT '[]',
            confidence REAL DEFAULT 0.0,
            llm_model TEXT DEFAULT '',
            rationale TEXT DEFAULT '',
            track_count INTEGER DEFAULT 0,
            analyzed_at TEXT NOT NULL
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_album_genre_tax_macro ON album_genre_taxonomy(macro_genre_id);")


_APP_SETTINGS_CACHE: Dict[str, Tuple[float, Optional[str]]] = {}


def get_app_setting(key: str, default: Optional[str] = None) -> Optional[str]:
    """Obtiene un valor de configuración persistente desde SQLite con caché ligera en memoria."""
    now = time.time()
    cached = _APP_SETTINGS_CACHE.get(key)
    if cached is not None and (now - cached[0]) < 5.0:
        return cached[1]
    if not DB_PATH.exists():
        return default
    try:
        with get_db_connection() as conn:
            row = conn.execute("SELECT value FROM app_settings WHERE key = ?;", (key,)).fetchone()
            val = row[0] if row else default
            _APP_SETTINGS_CACHE[key] = (now, val)
            return val
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return default
        raise


def set_app_setting(key: str, value: str) -> None:
    """Guarda o actualiza un valor de configuración en SQLite."""
    global _RECENT_FOLDERS_CACHE, _RECENT_FOLDERS_CACHE_TIME, _RECENT_FOLDERS_CACHE_STAMP
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO app_settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = excluded.updated_at;
            """,
            (key, value, now_iso),
        )
        conn.commit()
    _APP_SETTINGS_CACHE[key] = (time.time(), value)
    if key == "last_folder_path":
        _RECENT_FOLDERS_CACHE = None
        _RECENT_FOLDERS_CACHE_TIME = 0.0
        _RECENT_FOLDERS_CACHE_STAMP = None


def get_canonical_folder_root(folder_root: str, db_path: Path = DB_PATH) -> str:
    """
    Resuelve la ruta de carpeta a su versión canónica existente en SQLite,
    garantizando coherencia case-insensitive para Windows y rutas SMB/UNC (ej. \\g\\ vs \\G\\).
    """
    if not folder_root or not folder_root.strip():
        return folder_root
    normalized = folder_root.strip().rstrip("\\/")
    if not Path(db_path).exists():
        return folder_root
    try:
        with get_db_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT folder_root
                FROM tracks
                WHERE folder_root = ? COLLATE NOCASE
                   OR folder_root = ? COLLATE NOCASE
                LIMIT 1;
                """,
                (folder_root, normalized),
            ).fetchone()
            if row and row[0]:
                return row[0]
    except sqlite3.OperationalError:
        return normalized or folder_root
    return folder_root


def get_last_analyzed_folder() -> Optional[str]:
    """
    Obtiene la última ruta analizada.
    Prioriza app_settings['last_folder_path'], y si no existe busca la última folder_root en tracks.
    """
    saved = get_app_setting("last_folder_path")
    if saved:
        return get_canonical_folder_root(saved)
    with get_db_connection() as conn:
        row = conn.execute(
            """
            SELECT folder_root
            FROM tracks
            WHERE folder_root IS NOT NULL AND folder_root != ''
            ORDER BY id DESC
            LIMIT 1;
            """
        ).fetchone()
        if row and row[0]:
            canon = get_canonical_folder_root(row[0])
            set_app_setting("last_folder_path", canon)
            return canon
    return None


_RECENT_FOLDERS_CACHE: Optional[List[str]] = None
_RECENT_FOLDERS_CACHE_TIME: float = 0.0
_RECENT_FOLDERS_CACHE_STAMP: Optional[Tuple[int, int, int, int]] = None


def get_recent_folders() -> List[str]:
    """Obtiene una lista de carpetas analizadas recientemente sin duplicados."""
    global _RECENT_FOLDERS_CACHE, _RECENT_FOLDERS_CACHE_TIME, _RECENT_FOLDERS_CACHE_STAMP
    now = time.time()
    cur_stamp = get_db_file_stamp(DB_PATH)
    if _RECENT_FOLDERS_CACHE is not None and (
        (now - _RECENT_FOLDERS_CACHE_TIME) < 5.0
        or (cur_stamp == _RECENT_FOLDERS_CACHE_STAMP and (now - _RECENT_FOLDERS_CACHE_TIME) < 60.0)
    ):
        return list(_RECENT_FOLDERS_CACHE)

    recent: List[str] = []
    last = get_last_analyzed_folder()
    if last:
        recent.append(last)
    with get_db_connection() as conn:
        rows = conn.execute(
            """
            SELECT folder_root
            FROM tracks
            WHERE folder_root IS NOT NULL AND folder_root != ''
            GROUP BY folder_root
            ORDER BY MAX(id) DESC
            LIMIT 10;
            """
        ).fetchall()
        for r in rows:
            path_val = r[0]
            if path_val:
                canon = get_canonical_folder_root(path_val)
                if canon not in recent:
                    recent.append(canon)
    _RECENT_FOLDERS_CACHE = list(recent)
    _RECENT_FOLDERS_CACHE_TIME = now
    _RECENT_FOLDERS_CACHE_STAMP = cur_stamp
    return recent


def format_file_mtime_iso(mtime_epoch: Optional[float]) -> Optional[str]:
    """Convierte un timestamp st_mtime (epoch segundos) a ISO-8601 UTC o None si no es válido."""
    if mtime_epoch is None:
        return None
    try:
        ts = float(mtime_epoch)
        if ts <= 0.0:
            return None
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    except (OSError, OverflowError, ValueError, TypeError):
        return None


def register_scanned_files(
    file_paths: List[Path],
    folder_root: str,
    prebuilt_rows: Optional[List[tuple]] = None,
    db_path: Path = DB_PATH,
) -> int:
    """Inserta de forma masiva archivos nuevos con estado PENDING sin alterar los ya analizados."""
    now_iso = datetime.now(timezone.utc).isoformat()
    canonical_root = get_canonical_folder_root(folder_root)
    if prebuilt_rows is not None:
        rows = [
            (
                r[0],
                r[1],
                canonical_root,
                r[3],
                r[4],
                (r[5] if len(r) > 5 else None),
                now_iso,
            )
            for r in prebuilt_rows
        ]
    else:
        rows = []
        for p in file_paths:
            sz = 0
            added_iso: Optional[str] = None
            try:
                st = p.stat()
                sz = int(st.st_size)
                added_iso = format_file_mtime_iso(st.st_mtime)
            except OSError:
                pass
            rows.append(
                (
                    str(p),
                    p.name,
                    canonical_root,
                    p.suffix.lstrip(".").upper(),
                    sz,
                    added_iso,
                    now_iso,
                )
            )
    with get_db_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO tracks (
                file_path, file_name, folder_root, format, file_size_bytes, file_added_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_path COLLATE NOCASE) DO UPDATE SET
                folder_root = excluded.folder_root,
                file_size_bytes = CASE
                    WHEN excluded.file_size_bytes > 0 THEN excluded.file_size_bytes
                    ELSE tracks.file_size_bytes
                END,
                file_added_at = COALESCE(NULLIF(excluded.file_added_at, ''), tracks.file_added_at),
                updated_at = excluded.updated_at
            WHERE COALESCE(tracks.folder_root, '') != COALESCE(excluded.folder_root, '')
               OR (excluded.file_size_bytes > 0 AND COALESCE(tracks.file_size_bytes, 0) != excluded.file_size_bytes)
               OR (NULLIF(excluded.file_added_at, '') IS NOT NULL AND COALESCE(tracks.file_added_at, '') != excluded.file_added_at);
            """,
            rows,
        )
        conn.commit()
    invalidate_disk_delta_cache()
    return len(rows)


def sync_file_added_dates_from_disk(
    folder_roots: Optional[Sequence[str]] = None,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    """
    Rellena o sincroniza `tracks.file_added_at` usando `st_mtime` del sistema de archivos.
    Usa `os.scandir` recursivo sobre las carpetas raíz registradas (mínimo I/O en SMB/NAS)
    y fallback individual por `os.stat` para pistas fuera de las raíces escaneadas.
    """
    t0 = time.perf_counter()
    with get_db_connection(db_path) as conn:
        if folder_roots:
            canon_roots = [get_canonical_folder_root(r) for r in folder_roots if str(r or "").strip()]
            placeholders = ",".join("?" for _ in canon_roots)
            track_rows = conn.execute(
                f"SELECT id, file_path, folder_root FROM tracks WHERE folder_root COLLATE NOCASE IN ({placeholders});",
                canon_roots,
            ).fetchall()
        else:
            track_rows = conn.execute(
                "SELECT id, file_path, folder_root FROM tracks;"
            ).fetchall()

    total_tracks = len(track_rows)
    if total_tracks == 0:
        return {
            "total_tracks": 0,
            "updated": 0,
            "matched_via_scandir": 0,
            "matched_via_stat": 0,
            "missing": 0,
            "min_date": None,
            "max_date": None,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    # Recopilar raíces únicas existentes para barrido ultrarrápido con os.scandir
    unique_roots: List[str] = []
    seen_roots: set[str] = set()
    for r in track_rows:
        fr = str(r["folder_root"] or "").strip()
        if fr:
            k = fr.lower()
            if k not in seen_roots:
                seen_roots.add(k)
                unique_roots.append(fr)

    mtime_by_path: Dict[str, str] = {}
    for root_dir in unique_roots:
        if not os.path.isdir(root_dir):
            continue
        stack = [root_dir]
        while stack:
            curr = stack.pop()
            try:
                with os.scandir(curr) as it:
                    for entry in it:
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                stack.append(entry.path)
                            elif entry.is_file(follow_symlinks=False):
                                st = entry.stat(follow_symlinks=False)
                                iso = format_file_mtime_iso(st.st_mtime)
                                if iso:
                                    p_low = entry.path.lower()
                                    mtime_by_path[p_low] = iso
                                    p_norm = os.path.normpath(entry.path).lower()
                                    if p_norm != p_low:
                                        mtime_by_path[p_norm] = iso
                        except OSError:
                            continue
            except OSError:
                continue

    updates: List[Tuple[str, int]] = []
    matched_scandir = 0
    matched_stat = 0
    missing = 0
    min_date: Optional[str] = None
    max_date: Optional[str] = None

    for r in track_rows:
        tid = int(r["id"])
        fp = str(r["file_path"] or "")
        fp_low = fp.lower()
        iso = mtime_by_path.get(fp_low) or mtime_by_path.get(os.path.normpath(fp).lower())
        if iso:
            matched_scandir += 1
        else:
            try:
                st = os.stat(fp)
                iso = format_file_mtime_iso(st.st_mtime)
                if iso:
                    matched_stat += 1
            except OSError:
                iso = None
        if iso:
            updates.append((iso, tid))
            if min_date is None or iso < min_date:
                min_date = iso
            if max_date is None or iso > max_date:
                max_date = iso
        else:
            missing += 1

    if updates:
        with get_db_connection(db_path) as conn:
            conn.executemany(
                "UPDATE tracks SET file_added_at = ? WHERE id = ?;",
                updates,
            )
            conn.commit()
        invalidate_lastfm_overlay_cache()

    return {
        "total_tracks": total_tracks,
        "updated": len(updates),
        "matched_via_scandir": matched_scandir,
        "matched_via_stat": matched_stat,
        "missing": missing,
        "min_date": min_date,
        "max_date": max_date,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def get_pending_tracks_for_job(
    folder_root: str,
    target_preset_level: int,
    policy: str,
) -> List[Dict[str, Any]]:
    """
    Devuelve la cola de canciones que deben procesarse según la política elegida:
    - UNANALYZED_ONLY: Solo pistas con status != 'COMPLETED' o preset_level == 0.
    - UPGRADE_QUALITY: Pistas no analizadas O cuyo preset_level < target_preset_level.
    """
    canonical_root = get_canonical_folder_root(folder_root)
    with get_db_connection() as conn:
        if policy == "UNANALYZED_ONLY":
            cursor = conn.execute(
                """
                SELECT id, file_path, file_name, status, preset_analyzed, preset_level
                FROM tracks
                WHERE folder_root = ? COLLATE NOCASE AND (status != 'COMPLETED' OR preset_level = 0)
                ORDER BY id ASC;
                """,
                (canonical_root,),
            )
        else:  # UPGRADE_QUALITY
            cursor = conn.execute(
                """
                SELECT id, file_path, file_name, status, preset_analyzed, preset_level
                FROM tracks
                WHERE folder_root = ? COLLATE NOCASE 
                  AND (
                      status != 'COMPLETED' 
                      OR preset_level < ? 
                      OR (
                          preset_level >= 3 AND ? >= 3 
                          AND (
                              (
                                  (mert_embedding_blob IS NULL OR length(mert_embedding_blob) < 10)
                                  AND (mert_embedding_json IS NULL OR length(mert_embedding_json) < 5)
                              )
                              OR (
                                  (deep_embedding_blob IS NULL OR length(deep_embedding_blob) != 2048)
                                  AND (deep_embedding_json IS NULL OR length(deep_embedding_json) < 5)
                              )
                          )
                      )
                  )
                ORDER BY id ASC;
                """,
                (canonical_root, target_preset_level, target_preset_level),
            )
        return [dict(row) for row in cursor.fetchall()]


_DISK_DELTA_LOCK = threading.Lock()
_DISK_DELTA_CACHE: Dict[Tuple[str, str, Tuple[int, int, int, int]], Tuple[float, Dict[str, Any]]] = {}
_DISK_DELTA_TTL_SEC = 12.0


def invalidate_disk_delta_cache() -> None:
    """Invalida la caché en memoria del delta rápido entre disco y SQLite."""
    with _DISK_DELTA_LOCK:
        _DISK_DELTA_CACHE.clear()


def scan_folder_disk_delta(
    folder_root: str,
    db_path: Path = DB_PATH,
    max_scan_sec: float = 1.5,
) -> Dict[str, Any]:
    """
    Detecta de forma ultrarrápida (os.scandir, sin abrir ficheros) archivos de audio nuevos
    o eliminados en disco respecto a `tracks` en SQLite, con presupuesto máximo de tiempo.
    """
    clean_folder = (folder_root or "").strip()
    canonical_root = get_canonical_folder_root(clean_folder, db_path=db_path) if clean_folder else ""
    empty_res: Dict[str, Any] = {
        "disk_scanned": False,
        "disk_total_files": 0,
        "disk_new_files": 0,
        "disk_missing_files": 0,
        "disk_missing_completed": 0,
        "disk_new_album_dirs": 0,
    }
    if not canonical_root:
        return empty_res

    root_path = Path(canonical_root)
    try:
        if not root_path.exists() or not root_path.is_dir():
            return empty_res
    except OSError:
        return empty_res

    stamp = get_db_file_stamp(db_path)
    cache_key = (canonical_root.lower(), str(db_path), stamp)
    now = time.time()
    with _DISK_DELTA_LOCK:
        cached = _DISK_DELTA_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < _DISK_DELTA_TTL_SEC:
            return dict(cached[1])

    t0 = time.perf_counter()
    norm_root = os.path.normcase(os.path.normpath(canonical_root))

    with get_db_connection(db_path) as conn:
        db_rows = conn.execute(
            "SELECT file_path, status, artist, album FROM tracks WHERE folder_root = ? COLLATE NOCASE;",
            (canonical_root,),
        ).fetchall()
        try:
            analyzed_album_keys = {
                (str(r[0] or ""), str(r[1] or ""))
                for r in conn.execute(
                    "SELECT artist_norm, album_norm FROM lyric_albums WHERE llm_status = 'analyzed';"
                ).fetchall()
            }
        except sqlite3.OperationalError:
            analyzed_album_keys = set()

    db_norm_status: Dict[str, str] = {}
    db_dirs_all: Set[str] = set()
    db_dirs_analyzed_album: Set[str] = set()
    for r in db_rows:
        fp = str(r["file_path"] or "")
        if not fp:
            continue
        np_fp = os.path.normcase(os.path.normpath(fp))
        db_norm_status[np_fp] = str(r["status"] or "")
        parent_dir = os.path.dirname(np_fp)
        if parent_dir and parent_dir != norm_root:
            db_dirs_all.add(parent_dir)
            a_raw = str(r["artist"] or "").strip()
            alb_raw = str(r["album"] or "").strip()
            if a_raw and alb_raw and normalize_album_group_key(a_raw, alb_raw) in analyzed_album_keys:
                db_dirs_analyzed_album.add(parent_dir)

    disk_norm_paths: Set[str] = set()
    new_by_dir: Dict[str, int] = {}
    dirs_stack: List[str] = [str(root_path)]
    dirs_visited = 0

    while dirs_stack:
        dirs_visited += 1
        if (dirs_visited & 31) == 0 and (time.perf_counter() - t0) > max_scan_sec:
            return empty_res
        current_dir = dirs_stack.pop()
        try:
            with os.scandir(current_dir) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            dirs_stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            ext = os.path.splitext(entry.name)[1].lower()
                            if ext in SUPPORTED_EXTENSIONS:
                                np_p = os.path.normcase(os.path.normpath(entry.path))
                                disk_norm_paths.add(np_p)
                                if np_p not in db_norm_status:
                                    p_dir = os.path.dirname(np_p)
                                    new_by_dir[p_dir] = new_by_dir.get(p_dir, 0) + 1
                    except OSError:
                        continue
        except OSError:
            continue

    # Si la BD tiene pistas registradas pero el directorio parece vacío (ej. tests sintéticos o volumen desmontado), ignorar
    if db_norm_status and not disk_norm_paths:
        return empty_res

    disk_new_files = sum(new_by_dir.values())
    disk_missing_files = 0
    disk_missing_completed = 0
    for np_fp, st in db_norm_status.items():
        if np_fp not in disk_norm_paths:
            disk_missing_files += 1
            if st == "COMPLETED":
                disk_missing_completed += 1

    disk_new_album_dirs = 0
    for p_dir, cnt in new_by_dir.items():
        if not p_dir or p_dir == norm_root:
            continue
        if p_dir in db_dirs_analyzed_album:
            continue
        if cnt >= 2 or (cnt >= 1 and p_dir in db_dirs_all):
            disk_new_album_dirs += 1

    result = {
        "disk_scanned": True,
        "disk_total_files": len(disk_norm_paths),
        "disk_new_files": disk_new_files,
        "disk_missing_files": disk_missing_files,
        "disk_missing_completed": disk_missing_completed,
        "disk_new_album_dirs": disk_new_album_dirs,
    }
    with _DISK_DELTA_LOCK:
        if len(_DISK_DELTA_CACHE) > 16:
            _DISK_DELTA_CACHE.clear()
        _DISK_DELTA_CACHE[cache_key] = (time.time(), dict(result))
    return result


def count_pipeline_workload(
    folder_root: str,
    target_preset_level: int,
    policy: str,
    db_path: Path = DB_PATH,
) -> Dict[str, int]:
    """Cuenta las pistas pendientes por fase del pipeline según carpeta y política (solo lectura)."""
    clean_folder = (folder_root or "").strip()
    canonical_root = get_canonical_folder_root(clean_folder, db_path=db_path) if clean_folder else ""
    norm_root = os.path.normcase(os.path.normpath(canonical_root)) if canonical_root else ""

    if policy == "UNANALYZED_ONLY":
        audio_cond = "(status != 'COMPLETED' OR preset_level = 0)"
        audio_params: Tuple[Any, ...] = ()
    else:
        audio_cond = (
            "(status != 'COMPLETED' OR preset_level < ? "
            "OR (preset_level >= 3 AND ? >= 3 "
            "AND ("
            "((mert_embedding_blob IS NULL OR length(mert_embedding_blob) < 10) "
            "AND (mert_embedding_json IS NULL OR length(mert_embedding_json) < 5)) "
            "OR ((deep_embedding_blob IS NULL OR length(deep_embedding_blob) != 2048) "
            "AND (deep_embedding_json IS NULL OR length(deep_embedding_json) < 5))"
            ")))"
        )
        audio_params = (target_preset_level, target_preset_level)

    if canonical_root:
        folder_filter = "folder_root = ? COLLATE NOCASE"
        folder_params: Tuple[Any, ...] = (canonical_root,)
        audio_where = f"{folder_filter} AND {audio_cond}"
        new_where = f"{folder_filter} AND status != 'COMPLETED'"
    else:
        folder_filter = "1=1"
        folder_params = ()
        audio_where = audio_cond
        new_where = "status != 'COMPLETED'"

    unenriched_cond = (
        "status != 'ERROR' AND ("
        "external_metadata_json IS NULL OR external_metadata_json = '' "
        "OR external_metadata_json = '{}' "
        "OR external_metadata_json NOT LIKE '%\"status\": \"ENRICHED\"%'"
        ")"
    )

    with get_db_connection(db_path) as conn:
        folder_total = int(
            conn.execute(f"SELECT COUNT(*) FROM tracks WHERE {folder_filter};", folder_params).fetchone()[0] or 0
        )
        audio_pending = int(
            conn.execute(
                f"SELECT COUNT(*) FROM tracks WHERE {audio_where};",
                folder_params + audio_params,
            ).fetchone()[0]
            or 0
        )
        new_unanalyzed = int(
            conn.execute(f"SELECT COUNT(*) FROM tracks WHERE {new_where};", folder_params).fetchone()[0] or 0
        )
        unenriched = int(
            conn.execute(f"SELECT COUNT(*) FROM tracks WHERE {unenriched_cond};").fetchone()[0] or 0
        )
        completed_total = int(
            conn.execute("SELECT COUNT(*) FROM tracks WHERE status = 'COMPLETED';").fetchone()[0] or 0
        )

        # Álbumes en BD cuyas pistas aún no tienen captura lírica (PENDING o COMPLETED sin track_lyrics)
        uncaptured_album_candidates = 0
        try:
            analyzed_album_keys = {
                (str(r[0] or ""), str(r[1] or ""))
                for r in conn.execute(
                    "SELECT artist_norm, album_norm FROM lyric_albums WHERE llm_status = 'analyzed';"
                ).fetchall()
            }
            captured_album_rows = conn.execute(
                """
                SELECT DISTINCT t.artist, t.album
                FROM tracks t
                JOIN track_lyrics tl ON tl.track_id = t.id
                WHERE t.status = 'COMPLETED'
                  AND tl.lyrics_status IN ('found', 'synced')
                  AND TRIM(COALESCE(t.album, '')) != '';
                """
            ).fetchall()
            already_captured_keys = {
                normalize_album_group_key(str(r[0] or ""), str(r[1] or ""))
                for r in captured_album_rows
                if is_eligible_album_group(str(r[0] or ""), str(r[1] or ""))
            }

            uncaptured_rows = conn.execute(
                """
                SELECT t.file_path, t.artist, t.album, t.status
                FROM tracks t
                LEFT JOIN track_lyrics tl ON tl.track_id = t.id
                WHERE t.status != 'ERROR'
                  AND tl.track_id IS NULL
                  AND COALESCE(t.is_instrumental, 0) = 0;
                """
            ).fetchall()

            tag_groups: Dict[Tuple[str, str], int] = {}
            dir_groups: Dict[str, int] = {}
            for ur in uncaptured_rows:
                a_raw = str(ur["artist"] or "").strip()
                alb_raw = str(ur["album"] or "").strip()
                if a_raw and alb_raw:
                    if not is_eligible_album_group(a_raw, alb_raw):
                        continue
                    g_key = normalize_album_group_key(a_raw, alb_raw)
                    if g_key in analyzed_album_keys or g_key in already_captured_keys:
                        continue
                    tag_groups[g_key] = tag_groups.get(g_key, 0) + 1
                else:
                    fp = str(ur["file_path"] or "")
                    if fp:
                        p_dir = os.path.normcase(os.path.dirname(os.path.normpath(fp)))
                        if p_dir and p_dir != norm_root:
                            dir_groups[p_dir] = dir_groups.get(p_dir, 0) + 1

            uncaptured_album_candidates = sum(1 for c in tag_groups.values() if c >= 2) + sum(
                1 for c in dir_groups.values() if c >= 2
            )
        except sqlite3.OperationalError:
            uncaptured_album_candidates = 0

    return {
        "audio_pending": audio_pending,
        "new_unanalyzed": new_unanalyzed,
        "folder_total": folder_total,
        "unenriched": unenriched,
        "completed_total": completed_total,
        "uncaptured_album_candidates": uncaptured_album_candidates,
    }


def save_track_analysis_atomic(
    file_path: str,
    metadata: Dict[str, Any],
    preset_analyzed: str,
    preset_level: int,
    scalar_metrics: Dict[str, float],
    stats_metrics: Dict[str, Dict[str, float]],
    deep_embedding: Any,
    mert_embedding: Optional[Any] = None,
    conn: Optional[sqlite3.Connection] = None,
    auto_commit: bool = True,
    track_id: Optional[int] = None,
) -> None:
    """Realiza un COMMIT atómico (o reutiliza conexión activa) de una pista recién analizada."""
    now_iso = datetime.now(timezone.utc).isoformat()

    # Conversión directa a BLOB binario (float32) para rendimiento ultra-rápido en disco y RAM
    deep_blob = None
    if deep_embedding is not None and len(deep_embedding) > 0:
        if isinstance(deep_embedding, np.ndarray):
            deep_blob = deep_embedding.astype(np.float32).tobytes()
        else:
            deep_blob = np.array(deep_embedding, dtype=np.float32).tobytes()

    mert_blob = None
    if mert_embedding is not None and len(mert_embedding) > 0:
        if isinstance(mert_embedding, np.ndarray):
            mert_blob = mert_embedding.astype(np.float32).tobytes()
        else:
            mert_blob = np.array(mert_embedding, dtype=np.float32).tobytes()

    partial_hash = str(metadata.get("partial_hash") or "")
    camelot_code = str(metadata.get("camelot_code") or "")
    musical_key = str(metadata.get("musical_key") or "")
    is_live = 1 if (metadata.get("is_live") or scalar_metrics.get("is_live", 0.0) >= 0.5) else 0
    is_instrumental = 1 if (metadata.get("is_instrumental") or scalar_metrics.get("is_instrumental", 0.0) >= 0.5) else 0

    def _opt_pos_int(val: Any) -> Optional[int]:
        if val is None or isinstance(val, bool):
            return None
        try:
            iv = int(val)
            return iv if iv > 0 else None
        except Exception:
            return None

    disc_number = _opt_pos_int(metadata.get("disc_number"))
    track_number = _opt_pos_int(metadata.get("track_number"))

    params = (
        metadata.get("title", ""),
        metadata.get("artist", ""),
        metadata.get("album", ""),
        metadata.get("genre", ""),
        metadata.get("year"),
        disc_number,
        track_number,
        metadata.get("format", ""),
        metadata.get("bitrate_kbps"),
        metadata.get("sample_rate"),
        metadata.get("bit_depth"),
        metadata.get("channels"),
        partial_hash,
        partial_hash,
        camelot_code,
        musical_key,
        is_live,
        is_instrumental,
        preset_analyzed,
        preset_level,
        json.dumps(scalar_metrics),
        json.dumps(stats_metrics),
        deep_blob,
        mert_blob,
        now_iso,
        now_iso,
        file_path,
    )
    sql = """
        UPDATE tracks
        SET title = ?,
            artist = ?,
            album = ?,
            genre = ?,
            year = ?,
            disc_number = COALESCE(?, disc_number),
            track_number = COALESCE(?, track_number),
            format = ?,
            bitrate_kbps = ?,
            sample_rate = ?,
            bit_depth = ?,
            channels = ?,
            partial_hash = CASE WHEN ? != '' THEN ? ELSE partial_hash END,
            camelot_code = ?,
            musical_key = ?,
            is_live = ?,
            is_instrumental = ?,
            status = 'COMPLETED',
            preset_analyzed = ?,
            preset_level = ?,
            scalar_metrics_json = ?,
            stats_metrics_json = ?,
            deep_embedding_blob = COALESCE(?, deep_embedding_blob),
            mert_embedding_blob = COALESCE(?, mert_embedding_blob),
            deep_embedding_json = NULL,
            mert_embedding_json = NULL,
            error_message = NULL,
            analyzed_at = ?,
            updated_at = ?
        WHERE file_path = ? COLLATE NOCASE;
    """
    def _save_artwork_on_conn(active_conn: sqlite3.Connection) -> None:
        artwork_info = metadata.get("artwork_cache")
        if not isinstance(artwork_info, dict):
            return
        art_status = str(artwork_info.get("status") or "")
        if art_status not in ("FOUND", "NONE"):
            return
        tid = int(track_id) if track_id is not None else None
        if tid is None:
            id_row = active_conn.execute(
                "SELECT id FROM tracks WHERE file_path = ? COLLATE NOCASE;",
                (file_path,),
            ).fetchone()
            if not id_row:
                return
            tid = int(id_row["id"])
        active_conn.execute(
            """
            INSERT INTO track_artwork_cache (
                track_id, status, art_hash, file_size_bytes, file_mtime,
                width_sm, height_sm, width_md, height_md, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(track_id) DO UPDATE SET
                status = excluded.status,
                art_hash = excluded.art_hash,
                file_size_bytes = excluded.file_size_bytes,
                file_mtime = excluded.file_mtime,
                width_sm = excluded.width_sm,
                height_sm = excluded.height_sm,
                width_md = excluded.width_md,
                height_md = excluded.height_md,
                updated_at = excluded.updated_at;
            """,
            (
                tid,
                art_status,
                str(artwork_info.get("art_hash") or ""),
                int(artwork_info.get("file_size_bytes") or 0),
                float(artwork_info.get("file_mtime") or 0.0),
                int(artwork_info.get("width_sm") or 0),
                int(artwork_info.get("height_sm") or 0),
                int(artwork_info.get("width_md") or 0),
                int(artwork_info.get("height_md") or 0),
                now_iso,
            ),
        )

    if conn is not None:
        conn.execute(sql, params)
        _save_artwork_on_conn(conn)
        if auto_commit:
            conn.commit()
            invalidate_library_signature_cache()
    else:
        with get_db_connection() as new_conn:
            new_conn.execute(sql, params)
            _save_artwork_on_conn(new_conn)
            new_conn.commit()
        invalidate_library_signature_cache()


def reconcile_moved_track_by_hash(
    new_file_path: str,
    new_file_name: str,
    new_folder_root: str,
    partial_hash: str,
    file_size_bytes: int,
    conn: Optional[sqlite3.Connection] = None,
) -> bool:
    """
    Reconcilia una canción movida o renombrada si coincide el partial_hash y el tamaño (TASK-001).
    Actualiza su ruta y estado en SQLite sin necesidad de recalcular el análisis acústico.
    """
    if not partial_hash or file_size_bytes <= 0:
        return False
    
    canonical_root = get_canonical_folder_root(new_folder_root)
    now_iso = datetime.now(timezone.utc).isoformat()
    
    sql_find = """
        SELECT id, file_path, status, preset_level
        FROM tracks
        WHERE partial_hash = ? AND file_size_bytes = ? AND file_path != ? COLLATE NOCASE
        LIMIT 1;
    """
    
    def _do_reconcile(c: sqlite3.Connection) -> bool:
        row = c.execute(sql_find, (partial_hash, file_size_bytes, new_file_path)).fetchone()
        if not row:
            return False
        old_id = row["id"]
        old_path = row["file_path"]
        # Si el archivo original anterior ya no existe en el disco, es claramente un movimiento/renombrado
        if not Path(old_path).exists():
            c.execute(
                """
                UPDATE tracks
                SET file_path = ?,
                    file_name = ?,
                    folder_root = ?,
                    updated_at = ?
                WHERE id = ?;
                """,
                (new_file_path, new_file_name, canonical_root, now_iso, old_id),
            )
            return True
        return False

    if conn is not None:
        return _do_reconcile(conn)
    with get_db_connection() as new_conn:
        res = _do_reconcile(new_conn)
        if res:
            new_conn.commit()
        return res


def update_track_file_identity(
    track_id: int,
    file_size_bytes: int,
    partial_hash: str,
    db_path: Path = DB_PATH,
) -> None:
    """Actualiza tamaño y partial_hash de una pista tras modificar sus metadatos embebidos."""
    clean_size = int(file_size_bytes or 0)
    clean_hash = str(partial_hash or "").strip()
    if clean_size <= 0 or not clean_hash:
        return

    def _write() -> None:
        with get_db_connection(db_path) as conn:
            conn.execute(
                """
                UPDATE tracks
                SET file_size_bytes = ?, partial_hash = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?;
                """,
                (clean_size, clean_hash, int(track_id)),
            )
            conn.commit()

    _run_db_write_with_retry(_write)


def mark_track_error(
    file_path: str,
    error_msg: str,
    conn: Optional[sqlite3.Connection] = None,
    auto_commit: bool = True,
) -> None:
    """Registra un fallo de decodificación/análisis en una pista sin detener el lote."""
    now_iso = datetime.now(timezone.utc).isoformat()
    sql = """
        UPDATE tracks
        SET status = 'ERROR',
            error_message = ?,
            updated_at = ?
        WHERE file_path = ? COLLATE NOCASE;
    """
    params = (error_msg[:500], now_iso, file_path)

    if conn is not None:
        conn.execute(sql, params)
        if auto_commit:
            conn.commit()
            invalidate_library_signature_cache()
    else:
        with get_db_connection() as new_conn:
            new_conn.execute(sql, params)
            new_conn.commit()
        invalidate_library_signature_cache()


def delete_tracks_by_ids(
    track_ids: Sequence[int],
    conn: Optional[sqlite3.Connection] = None,
    auto_commit: bool = True,
    db_path: Path = DB_PATH,
) -> int:
    """
    Elimina de forma total y atómica las pistas indicadas y todas sus dependencias
    (letras, índice FTS5 de letras, temas líricos, álbumes líricos y referencias en scrobbles).
    """
    if not track_ids:
        return 0
    ids = list(dict.fromkeys(int(tid) for tid in track_ids))

    def _run_delete(target_conn: sqlite3.Connection) -> int:
        deleted_total = 0
        affected_topic_ids: set[int] = set()
        affected_album_ids: set[int] = set()
        chunk_size = 500
        for i in range(0, len(ids), chunk_size):
            chunk = ids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            for row in target_conn.execute(
                f"SELECT DISTINCT topic_id FROM track_lyric_topics WHERE track_id IN ({placeholders});",
                chunk,
            ):
                affected_topic_ids.add(int(row[0]))
            for row in target_conn.execute(
                f"SELECT DISTINCT album_id FROM album_lyric_tracks WHERE track_id IN ({placeholders});",
                chunk,
            ):
                affected_album_ids.add(int(row[0]))

            target_conn.execute(f"DELETE FROM track_lyrics_fts WHERE track_id IN ({placeholders});", chunk)
            target_conn.execute(f"DELETE FROM track_lyric_topics WHERE track_id IN ({placeholders});", chunk)
            target_conn.execute(f"DELETE FROM album_lyric_tracks WHERE track_id IN ({placeholders});", chunk)
            target_conn.execute(f"DELETE FROM track_lyrics WHERE track_id IN ({placeholders});", chunk)
            target_conn.execute(f"DELETE FROM track_artwork_cache WHERE track_id IN ({placeholders});", chunk)
            target_conn.execute(f"UPDATE user_scrobbles SET track_id = NULL WHERE track_id IN ({placeholders});", chunk)
            target_conn.execute(f"UPDATE user_plex_ratings SET track_id = NULL WHERE track_id IN ({placeholders});", chunk)
            cur = target_conn.execute(f"DELETE FROM tracks WHERE id IN ({placeholders});", chunk)
            deleted_total += int(cur.rowcount or 0)

        if deleted_total > 0:
            for tid in affected_topic_ids:
                target_conn.execute(
                    "UPDATE lyric_topics SET track_count = (SELECT COUNT(*) FROM track_lyric_topics WHERE topic_id = ?) WHERE id = ?;",
                    (tid, tid),
                )
            target_conn.execute("DELETE FROM lyric_topics WHERE track_count <= 0;")
            for aid in affected_album_ids:
                target_conn.execute(
                    "UPDATE lyric_albums SET track_count = (SELECT COUNT(*) FROM album_lyric_tracks WHERE album_id = ?) WHERE id = ?;",
                    (aid, aid),
                )
            target_conn.execute("DELETE FROM lyric_albums WHERE track_count <= 0;")
            target_conn.execute(
                "UPDATE lyric_macro_themes SET track_count = (SELECT COUNT(*) FROM track_lyrics WHERE macro_theme_id = lyric_macro_themes.id);"
            )
        return deleted_total

    if conn is not None:
        deleted = _run_delete(conn)
        if auto_commit and deleted > 0:
            conn.commit()
            invalidate_library_signature_cache()
        return deleted

    with get_db_connection(db_path) as new_conn:
        deleted = _run_delete(new_conn)
        if deleted > 0:
            new_conn.commit()
            invalidate_library_signature_cache()
        return deleted


def delete_track_by_path(
    file_path: str,
    conn: Optional[sqlite3.Connection] = None,
    auto_commit: bool = True,
    db_path: Path = DB_PATH,
) -> int:
    """Elimina una pista de la base de datos por su ruta de archivo (incluyendo letras y dependencias)."""
    def _find_ids(target_conn: sqlite3.Connection) -> List[int]:
        rows = target_conn.execute(
            "SELECT id FROM tracks WHERE file_path = ? COLLATE NOCASE;",
            (file_path,),
        ).fetchall()
        return [int(r[0]) for r in rows]

    if conn is not None:
        ids = _find_ids(conn)
        return delete_tracks_by_ids(ids, conn=conn, auto_commit=auto_commit, db_path=db_path)

    with get_db_connection(db_path) as new_conn:
        ids = _find_ids(new_conn)
        return delete_tracks_by_ids(ids, conn=new_conn, auto_commit=True, db_path=db_path)


def prune_missing_tracks_for_folder(
    folder_root: str,
    existing_file_paths: Sequence[str],
    db_path: Path = DB_PATH,
) -> int:
    """
    Compara las pistas registradas en SQLite para `folder_root` contra los archivos
    encontrados en disco y elimina completamente las que ya no existen.
    """
    canonical_root = get_canonical_folder_root(folder_root)
    present_norm = {os.path.normcase(os.path.normpath(p)) for p in existing_file_paths}
    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, file_path FROM tracks WHERE folder_root = ? COLLATE NOCASE;",
            (canonical_root,),
        ).fetchall()
        missing_ids = [
            int(row["id"])
            for row in rows
            if os.path.normcase(os.path.normpath(str(row["file_path"]))) not in present_norm
        ]
        if not missing_ids:
            return 0
        return delete_tracks_by_ids(missing_ids, conn=conn, auto_commit=True, db_path=db_path)


def prune_missing_tracks_in_db(db_path: Path = DB_PATH) -> int:
    """
    Verifica en disco las pistas registradas en SQLite y elimina completamente aquellas
    cuyo archivo ya no existe (solo en carpetas raíz actualmente accesibles para evitar
    borrar bibliotecas en discos externos desconectados).
    """
    with get_db_connection(db_path) as conn:
        rows = conn.execute("SELECT id, file_path, folder_root FROM tracks;").fetchall()
        if not rows:
            return 0
        accessible_roots: Dict[str, bool] = {}
        missing_ids: List[int] = []
        for row in rows:
            root = str(row["folder_root"] or "")
            if root:
                is_ok = accessible_roots.get(root)
                if is_ok is None:
                    is_ok = os.path.isdir(root)
                    accessible_roots[root] = is_ok
                if not is_ok:
                    continue
            f_path = str(row["file_path"] or "")
            if not f_path or not os.path.exists(f_path):
                missing_ids.append(int(row["id"]))
        if not missing_ids:
            return 0
        return delete_tracks_by_ids(missing_ids, conn=conn, auto_commit=True, db_path=db_path)


_LIBRARY_COUNTS_CACHE: Optional[Dict[str, int]] = None
_LIBRARY_COUNTS_CACHE_TIME: float = 0.0
_LIBRARY_COUNTS_CACHE_STAMP: Optional[Tuple[int, int, int, int]] = None


def get_library_summary_counts(db_path: Path = DB_PATH) -> Dict[str, int]:
    """Devuelve estadísticas agregadas de la librería en SQLite con caché ligera por huella de archivo."""
    global _LIBRARY_COUNTS_CACHE, _LIBRARY_COUNTS_CACHE_TIME, _LIBRARY_COUNTS_CACHE_STAMP
    now = time.time()
    use_cache = (db_path == DB_PATH)
    cur_stamp = get_db_file_stamp(db_path) if use_cache else None
    if use_cache and _LIBRARY_COUNTS_CACHE is not None:
        if (now - _LIBRARY_COUNTS_CACHE_TIME) < 2.5:
            return _LIBRARY_COUNTS_CACHE.copy()
        if cur_stamp == _LIBRARY_COUNTS_CACHE_STAMP and (now - _LIBRARY_COUNTS_CACHE_TIME) < 60.0:
            return _LIBRARY_COUNTS_CACHE.copy()

    with get_db_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN status = 'COMPLETED' THEN 1 ELSE 0 END), 0) AS completed,
                COALESCE(SUM(CASE WHEN status = 'PENDING' THEN 1 ELSE 0 END), 0) AS pending,
                COALESCE(SUM(CASE WHEN status = 'ERROR' THEN 1 ELSE 0 END), 0) AS errors,
                COALESCE(SUM(CASE WHEN status = 'COMPLETED' AND preset_analyzed = 'FAST' THEN 1 ELSE 0 END), 0) AS fast,
                COALESCE(SUM(CASE WHEN status = 'COMPLETED' AND preset_analyzed = 'DEEP' THEN 1 ELSE 0 END), 0) AS deep
            FROM tracks;
            """
        ).fetchone()
        try:
            art_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS cached_total,
                    COALESCE(SUM(CASE WHEN c.status = 'FOUND' THEN 1 ELSE 0 END), 0) AS cached_found,
                    COALESCE(SUM(CASE WHEN c.status = 'NONE' THEN 1 ELSE 0 END), 0) AS cached_none,
                    COUNT(DISTINCT CASE WHEN c.status = 'FOUND' AND c.art_hash != '' THEN c.art_hash END) AS unique_artworks
                FROM tracks t INDEXED BY idx_tracks_status_preset
                INNER JOIN track_artwork_cache c INDEXED BY idx_track_artwork_cover ON c.track_id = t.id;
                """
            ).fetchone()
        except sqlite3.OperationalError:
            art_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS cached_total,
                    COALESCE(SUM(CASE WHEN c.status = 'FOUND' THEN 1 ELSE 0 END), 0) AS cached_found,
                    COALESCE(SUM(CASE WHEN c.status = 'NONE' THEN 1 ELSE 0 END), 0) AS cached_none,
                    COUNT(DISTINCT CASE WHEN c.status = 'FOUND' AND c.art_hash != '' THEN c.art_hash END) AS unique_artworks
                FROM track_artwork_cache c
                INNER JOIN tracks t ON t.id = c.track_id;
                """
            ).fetchone()
    res = {
        "total": int(row["total"] or 0),
        "completed": int(row["completed"] or 0),
        "pending": int(row["pending"] or 0),
        "errors": int(row["errors"] or 0),
        "preset_fast": int(row["fast"] or 0),
        "preset_deep": int(row["deep"] or 0),
        "artwork_cached_total": int(art_row["cached_total"] or 0) if art_row else 0,
        "artwork_cached_found": int(art_row["cached_found"] or 0) if art_row else 0,
        "artwork_cached_none": int(art_row["cached_none"] or 0) if art_row else 0,
        "artwork_unique": int(art_row["unique_artworks"] or 0) if art_row else 0,
    }
    if use_cache:
        _LIBRARY_COUNTS_CACHE = res
        _LIBRARY_COUNTS_CACHE_TIME = now
        _LIBRARY_COUNTS_CACHE_STAMP = cur_stamp
    return res


_LIBRARY_SIGNATURE_CACHE: Optional[Tuple[int, str, int]] = None
_LIBRARY_SIGNATURE_CACHE_TIME: float = 0.0
_LIBRARY_SIGNATURE_CACHE_STAMP: Optional[Tuple[int, int, int, int]] = None


def invalidate_library_signature_cache() -> None:
    """Invalida las cachés en memoria de conteos y firma de librería."""
    global _LIBRARY_SIGNATURE_CACHE, _LIBRARY_SIGNATURE_CACHE_TIME, _LIBRARY_SIGNATURE_CACHE_STAMP
    global _LIBRARY_COUNTS_CACHE, _LIBRARY_COUNTS_CACHE_TIME, _LIBRARY_COUNTS_CACHE_STAMP
    global _RECENT_FOLDERS_CACHE, _RECENT_FOLDERS_CACHE_TIME, _RECENT_FOLDERS_CACHE_STAMP
    _LIBRARY_SIGNATURE_CACHE = None
    _LIBRARY_SIGNATURE_CACHE_TIME = 0.0
    _LIBRARY_SIGNATURE_CACHE_STAMP = None
    _LIBRARY_COUNTS_CACHE = None
    _LIBRARY_COUNTS_CACHE_TIME = 0.0
    _LIBRARY_COUNTS_CACHE_STAMP = None
    _RECENT_FOLDERS_CACHE = None
    _RECENT_FOLDERS_CACHE_TIME = 0.0
    _RECENT_FOLDERS_CACHE_STAMP = None
    invalidate_enrichment_summary_cache()


def get_completed_library_signature(db_path: Path = DB_PATH) -> tuple[int, str, int]:
    """Devuelve una firma acústica ligera (count, max_acoustic_date, sum_preset_level) con caché por huella.
    
    Usa el análisis acústico (analyzed_at) y no updated_at para que modificaciones de metadatos/tags
    no invaliden las proyecciones 3D ni las constelaciones calculadas.
    """
    global _LIBRARY_SIGNATURE_CACHE, _LIBRARY_SIGNATURE_CACHE_TIME, _LIBRARY_SIGNATURE_CACHE_STAMP
    now = time.time()
    use_cache = (db_path == DB_PATH)
    cur_stamp = get_db_file_stamp(db_path) if use_cache else None
    if use_cache and _LIBRARY_SIGNATURE_CACHE is not None:
        if (now - _LIBRARY_SIGNATURE_CACHE_TIME) < 5.0:
            return _LIBRARY_SIGNATURE_CACHE
        if cur_stamp == _LIBRARY_SIGNATURE_CACHE_STAMP and (now - _LIBRARY_SIGNATURE_CACHE_TIME) < 60.0:
            return _LIBRARY_SIGNATURE_CACHE

    with get_db_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS cnt,
                COALESCE(
                    MAX(
                        CASE
                            WHEN analyzed_at > '2026-11-07T03:11:26.242097+00:00' THEN analyzed_at
                            ELSE '2026-11-07T03:11:26.242097+00:00'
                        END
                    ),
                    '2026-11-07T03:11:26.242097+00:00'
                ) AS max_acoustic,
                COALESCE(SUM(preset_level), 0) AS sum_lvl
            FROM tracks
            WHERE status = 'COMPLETED';
            """
        ).fetchone()
    res = (int(row["cnt"] or 0), str(row["max_acoustic"] or ""), int(row["sum_lvl"] or 0))
    if use_cache:
        _LIBRARY_SIGNATURE_CACHE = res
        _LIBRARY_SIGNATURE_CACHE_TIME = now
        _LIBRARY_SIGNATURE_CACHE_STAMP = cur_stamp
    return res


def fetch_all_completed_tracks() -> List[Dict[str, Any]]:
    """Obtiene todas las canciones con análisis completado para la reducción de dimensionalidad con lectura BLOB ultra-rápida."""
    with get_db_connection() as conn:
        cursor = conn.execute(
            """
            SELECT id, file_path, file_name, title, artist, album, genre, year,
                   format, bitrate_kbps, sample_rate, bit_depth, channels,
                   partial_hash, camelot_code, musical_key, is_live, is_instrumental,
                   user_play_count, last_played_at,
                   COALESCE(user_rating, 0.0) AS user_rating,
                   COALESCE(plex_view_count, 0) AS plex_view_count,
                   plex_last_viewed_at,
                   file_added_at,
                   preset_analyzed, preset_level, scalar_metrics_json,
                   deep_embedding_blob, mert_embedding_blob,
                   deep_embedding_json, mert_embedding_json, analyzed_at
            FROM tracks
            WHERE status = 'COMPLETED'
            ORDER BY id ASC;
            """
        )
        results = []
        for row in cursor.fetchall():
            item = dict(row)
            item["scalar_metrics"] = json.loads(item.pop("scalar_metrics_json") or "{}")

            # Prioridad 1: BLOB binario (ultra-rápido con np.frombuffer en <0.01 ms)
            d_blob = item.pop("deep_embedding_blob", None)
            if d_blob:
                item["deep_embedding"] = np.frombuffer(d_blob, dtype=np.float32)
            else:
                d_json = item.pop("deep_embedding_json", None)
                if d_json and len(d_json) > 5:
                    item["deep_embedding"] = np.array(json.loads(d_json), dtype=np.float32)
                else:
                    item["deep_embedding"] = np.empty(0, dtype=np.float32)

            m_blob = item.pop("mert_embedding_blob", None)
            if m_blob:
                item["mert_embedding"] = np.frombuffer(m_blob, dtype=np.float32)
            else:
                m_json = item.pop("mert_embedding_json", None)
                if m_json and len(m_json) > 5:
                    item["mert_embedding"] = np.array(json.loads(m_json), dtype=np.float32)
                else:
                    item["mert_embedding"] = np.empty(0, dtype=np.float32)

            item.pop("deep_embedding_json", None)
            item.pop("mert_embedding_json", None)
            results.append(item)
        return results


def fetch_track_by_id(track_id: int) -> Optional[Dict[str, Any]]:
    """Obtiene el detalle completo de una canción por su ID."""
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM tracks WHERE id = ?;", (track_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["scalar_metrics"] = json.loads(item.pop("scalar_metrics_json") or "{}")
        item["statistical_metrics"] = json.loads(item.pop("stats_metrics_json") or "{}")
        item["external_metadata"] = json.loads(item.pop("external_metadata_json") or "{}")

        m_blob = item.pop("mert_embedding_blob", None)
        if m_blob:
            item["mert_embedding"] = np.frombuffer(m_blob, dtype=np.float32).tolist()
        else:
            m_json = item.pop("mert_embedding_json", None)
            item["mert_embedding"] = json.loads(m_json) if m_json and len(m_json) > 5 else []

        item.pop("deep_embedding_blob", None)
        item.pop("deep_embedding_json", None)
        item.pop("is_loved", None)
        item["user_rating"] = float(item.get("user_rating") or 0.0)
        item["plex_view_count"] = int(item.get("plex_view_count") or 0)
        item["macro_genre_id"] = int(item.get("macro_genre_id") or 0)
        item["macro_genre"] = str(item.get("macro_genre") or "")
        raw_subg = item.pop("clean_subgenres_json", None)
        try:
            parsed_subg = json.loads(raw_subg) if raw_subg else []
            item["clean_subgenres"] = [str(s).strip() for s in parsed_subg if str(s).strip()] if isinstance(parsed_subg, list) else []
        except Exception:
            item["clean_subgenres"] = []
        return item


def clear_database(db_path: Path = DB_PATH) -> Dict[str, int]:
    """Elimina todas las canciones indexadas, reinicia secuencias y compacta la base de datos."""
    with get_db_connection(db_path) as conn:
        for tbl in ("album_genre_taxonomy", "album_lyric_tracks", "lyric_albums", "track_lyric_topics", "track_lyrics", "lyric_topics", "track_artwork_cache", "tracks", "user_scrobbles", "user_plex_ratings"):
            try:
                conn.execute(f"DELETE FROM {tbl};")
            except sqlite3.OperationalError:
                pass
        try:
            conn.execute("UPDATE lyric_macro_themes SET track_count = 0;")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute("DELETE FROM track_lyrics_fts;")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('tracks', 'user_scrobbles', 'user_plex_ratings', 'lyric_topics', 'lyric_albums', 'album_genre_taxonomy');")
        except sqlite3.OperationalError:
            pass
        conn.commit()
        conn.isolation_level = None
        conn.execute("VACUUM;")
    invalidate_library_signature_cache()
    invalidate_enrichment_summary_cache()
    invalidate_lyrics_summary_cache()
    invalidate_lastfm_overlay_cache()
    invalidate_genre_taxonomy_overlay_cache()
    return get_library_summary_counts(db_path)


def clear_lyrics_database(target: str = "all", db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Elimina selectivamente resultados de captura de letras, análisis IA de canciones o perfiles de álbum."""
    if target not in ("all", "lyrics", "tracks_llm", "albums"):
        raise ValueError(f"Objetivo de borrado no válido: {target}")

    def _safe_exec(conn: sqlite3.Connection, sql: str) -> None:
        try:
            conn.execute(sql)
        except sqlite3.OperationalError:
            pass

    with get_db_connection(db_path) as conn:
        if target in ("all", "albums"):
            _safe_exec(conn, "DELETE FROM album_lyric_tracks;")
            _safe_exec(conn, "DELETE FROM lyric_albums;")
            _safe_exec(conn, "DELETE FROM sqlite_sequence WHERE name = 'lyric_albums';")

        if target in ("all", "tracks_llm"):
            _safe_exec(conn, "DELETE FROM track_lyric_topics;")
            _safe_exec(conn, "DELETE FROM lyric_topics;")
            _safe_exec(conn, "DELETE FROM sqlite_sequence WHERE name = 'lyric_topics';")
            _safe_exec(conn, "UPDATE lyric_macro_themes SET track_count = 0;")
            if target == "tracks_llm":
                _safe_exec(
                    conn,
                    """
                    UPDATE track_lyrics
                    SET llm_status = CASE
                            WHEN lyrics_status IN ('found', 'synced')
                             AND LENGTH(TRIM(COALESCE(plain_lyrics, ''))) > 0
                            THEN 'pending'
                            ELSE 'skipped'
                        END,
                        llm_model = '',
                        macro_theme_id = NULL,
                        sub_topics_json = '[]',
                        summary = '',
                        emotional_tone = '',
                        lyric_valence = NULL,
                        poetic_density = NULL,
                        key_quote = '',
                        lyric_embedding_blob = NULL,
                        lyric_chunks_json = '[]',
                        lyric_chunks_embedding_blob = NULL,
                        llm_analyzed_at = NULL,
                        error_message = '';
                    """,
                )
                _safe_exec(conn, "UPDATE track_lyrics_fts SET summary = '', sub_topics = '', key_quote = '';")
                _safe_exec(conn, "DELETE FROM track_lyrics_fts WHERE COALESCE(plain_lyrics, '') = '';")

        if target == "lyrics":
            _safe_exec(
                conn,
                """
                UPDATE track_lyrics
                SET lyrics_status = 'pending',
                    source = '',
                    language = '',
                    is_synced = 0,
                    plain_lyrics = '',
                    synced_lrc = '',
                    lyric_line_count = 0,
                    lyric_chunks_json = '[]',
                    lyric_chunks_embedding_blob = NULL,
                    fetched_at = NULL;
                """,
            )
            _safe_exec(conn, "DELETE FROM track_lyrics WHERE COALESCE(llm_status, 'pending') != 'analyzed';")
            _safe_exec(conn, "UPDATE track_lyrics_fts SET plain_lyrics = '';")
            _safe_exec(
                conn,
                """
                DELETE FROM track_lyrics_fts
                WHERE COALESCE(summary, '') = ''
                  AND COALESCE(sub_topics, '') = ''
                  AND COALESCE(key_quote, '') = '';
                """,
            )

        if target == "all":
            _safe_exec(conn, "DELETE FROM track_lyrics;")
            _safe_exec(conn, "DELETE FROM track_lyrics_fts;")

        conn.commit()
    invalidate_lyrics_summary_cache()
    return get_lyrics_library_summary(db_path)


# ---------------------------------------------------------------------------
# Helpers de Letras, Macro-Temas, Clustering Temático y FTS5 (Lyrics & LLM)
# ---------------------------------------------------------------------------

_lyrics_summary_cache: Dict[str, Any] = {
    "sig": None,
    "summary": None,
    "stamp": None,
    "ts": 0.0,
    "macro_sig": None,
    "macro_themes": None,
    "topics_cache": {},
}
_LYRICS_OVERLAY_SIG_CACHE: Optional[Tuple[int, int, str, str]] = None
_LYRICS_OVERLAY_SIG_CACHE_TIME: float = 0.0
_LASTFM_OVERLAY_SIG_CACHE: Optional[Tuple[int, int, int, str]] = None
_LASTFM_OVERLAY_SIG_CACHE_TIME: float = 0.0
_LASTFM_GRAPH_RAG_SIG_CACHE: Optional[Tuple[int, int]] = None
_LASTFM_GRAPH_RAG_SIG_CACHE_TIME: float = 0.0
_GENRE_TAXONOMY_OVERLAY_SIG_CACHE: Optional[Tuple[int, int, str]] = None
_GENRE_TAXONOMY_OVERLAY_SIG_CACHE_TIME: float = 0.0
_LASTFM_SUMMARY_CACHE: Optional[Dict[str, Any]] = None
_LASTFM_SUMMARY_CACHE_TIME: float = 0.0
_LASTFM_SUMMARY_CACHE_STAMP: Optional[Tuple[int, int, int, int]] = None
_PLEX_SUMMARY_CACHE: Optional[Dict[str, Any]] = None
_PLEX_SUMMARY_CACHE_TIME: float = 0.0
_PLEX_SUMMARY_CACHE_STAMP: Optional[Tuple[int, int, int, int]] = None


def invalidate_genre_taxonomy_overlay_cache() -> None:
    """Invalida la caché de firma del overlay de taxonomía de géneros."""
    global _GENRE_TAXONOMY_OVERLAY_SIG_CACHE, _GENRE_TAXONOMY_OVERLAY_SIG_CACHE_TIME
    _GENRE_TAXONOMY_OVERLAY_SIG_CACHE = None
    _GENRE_TAXONOMY_OVERLAY_SIG_CACHE_TIME = 0.0


def invalidate_lastfm_overlay_cache() -> None:
    """Invalida la caché de firma del overlay de reproducciones Last.fm y resúmenes Last.fm/Plex."""
    global _LASTFM_OVERLAY_SIG_CACHE, _LASTFM_OVERLAY_SIG_CACHE_TIME
    global _LASTFM_SUMMARY_CACHE, _LASTFM_SUMMARY_CACHE_TIME, _LASTFM_SUMMARY_CACHE_STAMP
    global _PLEX_SUMMARY_CACHE, _PLEX_SUMMARY_CACHE_TIME, _PLEX_SUMMARY_CACHE_STAMP
    _LASTFM_OVERLAY_SIG_CACHE = None
    _LASTFM_OVERLAY_SIG_CACHE_TIME = 0.0
    _LASTFM_SUMMARY_CACHE = None
    _LASTFM_SUMMARY_CACHE_TIME = 0.0
    _LASTFM_SUMMARY_CACHE_STAMP = None
    _PLEX_SUMMARY_CACHE = None
    _PLEX_SUMMARY_CACHE_TIME = 0.0
    _PLEX_SUMMARY_CACHE_STAMP = None


def invalidate_lyrics_summary_cache() -> None:
    """Invalida la caché de resumen de letras y temas."""
    global _LYRICS_OVERLAY_SIG_CACHE, _LYRICS_OVERLAY_SIG_CACHE_TIME
    _lyrics_summary_cache["sig"] = None
    _lyrics_summary_cache["summary"] = None
    _lyrics_summary_cache["stamp"] = None
    _lyrics_summary_cache["ts"] = 0.0
    _lyrics_summary_cache["macro_sig"] = None
    _lyrics_summary_cache["macro_themes"] = None
    _lyrics_summary_cache["topics_cache"] = {}
    _LYRICS_OVERLAY_SIG_CACHE = None
    _LYRICS_OVERLAY_SIG_CACHE_TIME = 0.0


def _normalize_topic_name(raw: str) -> str:
    """Normaliza el nombre de un sub-tema eliminando tildes y espacios redundantes."""
    text = raw or ""
    if text and not text.isascii():
        text = unicodedata.normalize("NFKD", text).translate(_COMBINING_MARKS_TABLE)
    return re.sub(r"\s+", " ", text.lower()).strip()


_INVALID_ALBUM_GROUP_NAMES = {
    "",
    "unknown",
    "unknown album",
    "desconocido",
    "album desconocido",
    "single",
    "singles",
    "n/a",
    "none",
    "null",
    "sin album",
}
_COMPILATION_ARTIST_NAMES = {
    "",
    "unknown",
    "unknown artist",
    "artista desconocido",
    "desconocido",
    "various artists",
    "varios artistas",
    "va",
    "v.a.",
    "n/a",
    "none",
    "null",
}


def normalize_album_group_key(artist: str, album: str) -> Tuple[str, str]:
    """Devuelve la clave normalizada (artist_norm, album_norm) para agrupar álbumes sin colisiones."""
    return _normalize_topic_name(artist), _normalize_topic_name(album)


def is_eligible_album_group(artist: str, album: str) -> bool:
    """Indica si (artist, album) representa un álbum válido y no genérico ni recopilatorio multi-artista."""
    a_norm, alb_norm = normalize_album_group_key(artist, album)
    if a_norm in _COMPILATION_ARTIST_NAMES or alb_norm in _INVALID_ALBUM_GROUP_NAMES:
        return False
    return True


def _sanitize_fts5_query(raw_query: str) -> str:
    """Construye una consulta FTS5 segura por prefijos/términos (AND entre todos los tokens)."""
    tokens = re.findall(r"[0-9A-Za-zÀ-ÿ_]{2,}", raw_query or "")
    if not tokens:
        return ""
    safe_terms = [f'"{tok}"*' if len(tok) >= 3 else f'"{tok}"' for tok in tokens[:12]]
    return " AND ".join(safe_terms)


def _sync_track_lyrics_fts(
    conn: sqlite3.Connection,
    track_id: int,
    title: str = "",
    artist: str = "",
    plain_lyrics: str = "",
    summary: str = "",
    sub_topics_text: str = "",
    key_quote: str = "",
    album: Optional[str] = None,
) -> None:
    """Actualiza el índice FTS5 de una pista de manera atómica."""
    if not _FTS5_AVAILABLE:
        return
    try:
        eff_album = album
        if eff_album is None:
            row = conn.execute("SELECT album FROM tracks WHERE id = ?;", (track_id,)).fetchone()
            eff_album = str(row["album"] or "") if row else ""
        conn.execute("DELETE FROM track_lyrics_fts WHERE track_id = ?;", (track_id,))
        if plain_lyrics or summary or sub_topics_text or key_quote:
            conn.execute(
                """
                INSERT INTO track_lyrics_fts (
                    track_id, title, artist, album, plain_lyrics, summary, sub_topics, key_quote
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    int(track_id),
                    title or "",
                    artist or "",
                    eff_album or "",
                    plain_lyrics or "",
                    summary or "",
                    sub_topics_text or "",
                    key_quote or "",
                ),
            )
    except sqlite3.OperationalError:
        pass


def refresh_macro_theme_counts(conn: sqlite3.Connection) -> None:
    """Recalcula el contador de pistas por cada uno de los macro-temas en una sola pasada."""
    rows = conn.execute(
        """
        SELECT tl.macro_theme_id, COUNT(*) AS cnt
        FROM track_lyrics tl
        JOIN tracks t ON t.id = tl.track_id
        WHERE tl.llm_status = 'analyzed'
          AND tl.macro_theme_id IS NOT NULL
          AND t.status = 'COMPLETED'
        GROUP BY tl.macro_theme_id;
        """
    ).fetchall()
    counts = {int(r[0]): int(r[1]) for r in rows if r[0] is not None}
    conn.execute("UPDATE lyric_macro_themes SET track_count = 0;")
    if counts:
        conn.executemany(
            "UPDATE lyric_macro_themes SET track_count = ? WHERE id = ?;",
            [(cnt, mid) for mid, cnt in counts.items()],
        )


def get_lyrics_overlay_signature(db_path: Path = DB_PATH) -> Tuple[int, int, str, str]:
    """Firma ligera para detectar cambios en letras/temas sin invalidar cachés acústicas 3D."""
    global _LYRICS_OVERLAY_SIG_CACHE, _LYRICS_OVERLAY_SIG_CACHE_TIME
    now = time.time()
    use_cache = (db_path == DB_PATH)
    if use_cache and _LYRICS_OVERLAY_SIG_CACHE is not None and (now - _LYRICS_OVERLAY_SIG_CACHE_TIME) < 3.0:
        return _LYRICS_OVERLAY_SIG_CACHE
    try:
        with get_db_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN llm_status = 'analyzed' THEN 1 ELSE 0 END), 0),
                    COALESCE(MAX(fetched_at), ''),
                    COALESCE(MAX(llm_analyzed_at), '')
                FROM track_lyrics;
                """
            ).fetchone()
            res = (0, 0, "", "") if not row else (int(row[0] or 0), int(row[1] or 0), str(row[2] or ""), str(row[3] or ""))
            if use_cache:
                _LYRICS_OVERLAY_SIG_CACHE = res
                _LYRICS_OVERLAY_SIG_CACHE_TIME = now
            return res
    except sqlite3.OperationalError:
        return (0, 0, "", "")


def fetch_lyrics_overlay_map(db_path: Path = DB_PATH) -> Dict[int, Dict[str, Any]]:
    """Mapa compacto track_id -> métricas/estado lírico para superponer en la galaxia 3D."""
    result: Dict[int, Dict[str, Any]] = {}
    try:
        with get_db_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT
                    track_id,
                    lyrics_status,
                    llm_status,
                    COALESCE(macro_theme_id, 0) AS macro_theme_id,
                    COALESCE(lyric_valence, 0.0) AS lyric_valence,
                    COALESCE(poetic_density, 0.0) AS poetic_density
                FROM track_lyrics;
                """
            ).fetchall()
            for r in rows:
                tid = int(r["track_id"])
                status = str(r["lyrics_status"] or "pending")
                if str(r["llm_status"] or "") == "analyzed" and status in ("found", "synced"):
                    overlay_status = "analyzed"
                else:
                    overlay_status = status
                result[tid] = {
                    "lyrics_status": overlay_status,
                    "lyric_macro_theme_id": int(r["macro_theme_id"] or 0),
                    "lyric_valence": float(r["lyric_valence"] or 0.0),
                    "poetic_density": float(r["poetic_density"] or 0.0),
                }
    except sqlite3.OperationalError:
        return {}
    return result


def sync_instrumental_tracks_to_lyrics(db_path: Path = DB_PATH) -> int:
    """Marca automáticamente las pistas instrumentales (DSP o metadatos explícitos) para omitir búsqueda de letras."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_db_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO track_lyrics (
                track_id, lyrics_status, source, llm_status, fetched_at
            )
            SELECT
                id,
                'instrumental',
                CASE
                    WHEN COALESCE(is_instrumental, 0) = 1 THEN 'instrumental_dsp'
                    ELSE 'instrumental_tag'
                END,
                'skipped',
                ?
            FROM tracks
            WHERE status = 'COMPLETED'
              AND (
                  COALESCE(is_instrumental, 0) = 1
                  OR (
                      LOWER(COALESCE(title, '')) NOT LIKE '%vocal%'
                      AND (
                          LOWER(COALESCE(title, '')) LIKE '%(instrumental)%'
                          OR LOWER(COALESCE(title, '')) LIKE '%[instrumental]%'
                          OR LOWER(COALESCE(title, '')) LIKE '%(score)%'
                          OR LOWER(COALESCE(title, '')) LIKE '%[score]%'
                          OR LOWER(COALESCE(album, '')) LIKE '%(instrumentals)%'
                          OR LOWER(COALESCE(album, '')) LIKE '% instrumentals'
                      )
                  )
              );
            """,
            (now_iso,),
        )
        changed = cur.rowcount or 0
        conn.commit()
    if changed > 0:
        invalidate_lyrics_summary_cache()
    return int(changed)


def get_lyrics_albums_signature(db_path: Path = DB_PATH) -> Tuple[int, str]:
    """Firma ligera para detectar cambios en perfiles temáticos de álbumes."""
    try:
        with get_db_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(MAX(llm_analyzed_at), '')
                FROM lyric_albums
                WHERE llm_status = 'analyzed';
                """
            ).fetchone()
            return (0, "") if not row else (int(row[0] or 0), str(row[1] or ""))
    except sqlite3.OperationalError:
        return (0, "")


def get_lyrics_library_summary(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Estadísticas consolidadas de captura lírica, análisis LLM y temas en SQLite."""
    use_stamp_cache = (db_path == DB_PATH)
    now = time.time()
    cur_stamp = get_db_file_stamp(db_path) if use_stamp_cache else None
    if (
        use_stamp_cache
        and _lyrics_summary_cache["summary"] is not None
        and _lyrics_summary_cache.get("stamp") == cur_stamp
        and (now - float(_lyrics_summary_cache.get("ts") or 0.0)) < 60.0
    ):
        return dict(_lyrics_summary_cache["summary"])

    sig = (
        str(db_path),
        get_completed_library_signature(db_path),
        get_lyrics_overlay_signature(db_path),
        get_lyrics_albums_signature(db_path),
    )
    if _lyrics_summary_cache["sig"] == sig and _lyrics_summary_cache["summary"] is not None:
        if use_stamp_cache:
            _lyrics_summary_cache["stamp"] = cur_stamp
            _lyrics_summary_cache["ts"] = now
        return dict(_lyrics_summary_cache["summary"])

    with get_db_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_completed,
                COALESCE(SUM(CASE
                    WHEN COALESCE(tl.lyrics_status, '') = 'instrumental'
                      OR (tl.track_id IS NULL AND COALESCE(t.is_instrumental, 0) = 1)
                    THEN 1 ELSE 0 END), 0) AS instrumental_tracks,
                COALESCE(SUM(CASE WHEN tl.lyrics_status IN ('found', 'synced') THEN 1 ELSE 0 END), 0) AS lyrics_found,
                COALESCE(SUM(CASE WHEN tl.lyrics_status = 'synced' OR COALESCE(tl.is_synced, 0) = 1 THEN 1 ELSE 0 END), 0) AS lyrics_synced,
                COALESCE(SUM(CASE WHEN tl.lyrics_status = 'not_found' THEN 1 ELSE 0 END), 0) AS lyrics_not_found,
                COALESCE(SUM(CASE WHEN tl.lyrics_status = 'error' THEN 1 ELSE 0 END), 0) AS lyrics_error,
                COALESCE(SUM(CASE WHEN tl.llm_status = 'analyzed' THEN 1 ELSE 0 END), 0) AS llm_analyzed,
                COALESCE(SUM(CASE WHEN tl.lyrics_status IN ('found', 'synced') AND COALESCE(tl.llm_status, 'pending') IN ('pending', 'error') THEN 1 ELSE 0 END), 0) AS llm_pending,
                COALESCE(SUM(CASE WHEN tl.llm_status = 'error' THEN 1 ELSE 0 END), 0) AS llm_error
            FROM tracks t INDEXED BY idx_tracks_lyrics_cover
            LEFT JOIN track_lyrics tl INDEXED BY idx_track_lyrics_cover ON tl.track_id = t.id
            WHERE t.status = 'COMPLETED';
            """
        ).fetchone()

        total_completed = int(row["total_completed"] or 0)
        instrumental_tracks = int(row["instrumental_tracks"] or 0)
        lyrics_found = int(row["lyrics_found"] or 0)
        lyrics_synced = int(row["lyrics_synced"] or 0)
        lyrics_not_found = int(row["lyrics_not_found"] or 0)
        lyrics_error = int(row["lyrics_error"] or 0)
        lyrics_pending = max(0, total_completed - instrumental_tracks - lyrics_found - lyrics_not_found - lyrics_error)

        src_rows = conn.execute(
            """
            SELECT tl.source, COUNT(*) AS c
            FROM track_lyrics tl INDEXED BY idx_track_lyrics_cover
            JOIN tracks t INDEXED BY idx_tracks_lyrics_cover ON t.id = tl.track_id
            WHERE t.status = 'COMPLETED' AND COALESCE(tl.source, '') != ''
            GROUP BY tl.source;
            """
        ).fetchall()
        source_counts = {str(r["source"]): int(r["c"]) for r in src_rows}

        lang_rows = conn.execute(
            """
            SELECT tl.language, COUNT(*) AS c
            FROM track_lyrics tl INDEXED BY idx_track_lyrics_cover
            JOIN tracks t INDEXED BY idx_tracks_lyrics_cover ON t.id = tl.track_id
            WHERE t.status = 'COMPLETED' AND COALESCE(tl.language, '') != ''
            GROUP BY tl.language
            ORDER BY c DESC
            LIMIT 12;
            """
        ).fetchall()
        language_counts = {str(r["language"]): int(r["c"]) for r in lang_rows}

        topics_count_row = conn.execute("SELECT COUNT(*) FROM lyric_topics WHERE track_count > 0;").fetchone()
        macro_pop_row = conn.execute(
            "SELECT COUNT(DISTINCT macro_theme_id) FROM track_lyrics WHERE llm_status = 'analyzed' AND macro_theme_id IS NOT NULL;"
        ).fetchone()

        raw_llm_pending = int(row["llm_pending"] or 0)
        llm_pending = raw_llm_pending
        if raw_llm_pending > 0:
            pending_ids = [
                int(r[0])
                for r in conn.execute(
                    """
                    SELECT t.id
                    FROM tracks t INDEXED BY idx_tracks_lyrics_cover
                    JOIN track_lyrics tl INDEXED BY idx_track_lyrics_cover ON tl.track_id = t.id
                    WHERE t.status = 'COMPLETED'
                      AND tl.lyrics_status IN ('found', 'synced')
                      AND COALESCE(tl.llm_status, 'pending') IN ('pending', 'error');
                    """
                ).fetchall()
            ]
            llm_pending = 0
            for i in range(0, len(pending_ids), 900):
                chunk = pending_ids[i : i + 900]
                ph = ",".join("?" for _ in chunk)
                cnt_row = conn.execute(
                    f"SELECT COUNT(*) FROM track_lyrics WHERE track_id IN ({ph}) AND LENGTH(TRIM(COALESCE(plain_lyrics, ''))) > 15;",
                    chunk,
                ).fetchone()
                llm_pending += int(cnt_row[0] or 0) if cnt_row else 0

        try:
            analyzed_album_keys = {
                (str(r["artist_norm"] or ""), str(r["album_norm"] or ""))
                for r in conn.execute(
                    "SELECT artist_norm, album_norm FROM lyric_albums WHERE llm_status = 'analyzed';"
                ).fetchall()
            }
            albums_analyzed = len(analyzed_album_keys)
        except sqlite3.OperationalError:
            analyzed_album_keys = set()
            albums_analyzed = 0

        eligible_album_rows = conn.execute(
            """
            SELECT t.id, t.artist AS a_raw, t.album AS alb_raw, t.title AS t_title
            FROM tracks t INDEXED BY idx_tracks_lyrics_cover
            JOIN track_lyrics tl INDEXED BY idx_track_lyrics_cover ON tl.track_id = t.id
            WHERE t.status = 'COMPLETED'
              AND tl.lyrics_status IN ('found', 'synced')
              AND COALESCE(tl.lyric_line_count, 0) > 0
              AND TRIM(COALESCE(t.album, '')) != '';
            """
        ).fetchall()
        grouped_albums: Dict[Tuple[str, str], List[Tuple[int, str]]] = {}
        for r in eligible_album_rows:
            a_raw = str(r["a_raw"] or "").strip()
            alb_raw = str(r["alb_raw"] or "").strip()
            t_title = str(r["t_title"] or "").strip()
            if not is_eligible_album_group(a_raw, alb_raw):
                continue
            if "vocal" not in t_title.lower() and _ALBUM_TRACK_INST_RE.search(t_title):
                continue
            key = normalize_album_group_key(a_raw, alb_raw)
            grouped_albums.setdefault(key, []).append((int(r["id"]), t_title))

        eligible_keys: set[Tuple[str, str]] = set()
        need_check_keys: List[Tuple[str, str]] = []
        need_check_ids: List[int] = []
        for key, trs in grouped_albums.items():
            if len(trs) < 2:
                continue
            if key in analyzed_album_keys:
                eligible_keys.add(key)
            else:
                need_check_keys.append(key)
                for tid, _ in trs:
                    need_check_ids.append(tid)

        if need_check_keys:
            lyrics_by_id: Dict[int, str] = {}
            for i in range(0, len(need_check_ids), 900):
                chunk = need_check_ids[i : i + 900]
                ph = ",".join("?" for _ in chunk)
                for lr in conn.execute(
                    f"SELECT track_id, plain_lyrics FROM track_lyrics WHERE track_id IN ({ph});",
                    chunk,
                ):
                    lyrics_by_id[int(lr["track_id"])] = str(lr["plain_lyrics"] or "")

            for key in need_check_keys:
                valid = [
                    (tid, t_title, lyrics_by_id.get(tid, ""))
                    for tid, t_title in grouped_albums[key]
                    if len(lyrics_by_id.get(tid, "").strip()) > 15
                ]
                if len(valid) < 2:
                    continue
                valid.sort(
                    key=lambda item: (
                        1 if _ALBUM_TRACK_ALT_VARIANT_RE.search(item[1]) else 0,
                        1 if _ALBUM_TRACK_VARIANT_STRIP_RE.search(item[1]) else 0,
                        item[0],
                    )
                )
                seen_title_lyrics: set[Tuple[str, str]] = set()
                seen_base_titles: set[str] = set()
                deduped_count = 0
                for _tid, t_title, pl in valid:
                    base_title = (
                        _normalize_topic_name(_ALBUM_TRACK_VARIANT_STRIP_RE.sub("", t_title))
                        or _normalize_topic_name(t_title)
                    )
                    lyrics_norm = re.sub(r"\s+", " ", _normalize_topic_name(pl)).strip()
                    lyrics_hash = hashlib.blake2b(lyrics_norm.encode("utf-8"), digest_size=16).hexdigest()
                    if (base_title, lyrics_hash) in seen_title_lyrics:
                        continue
                    if base_title in seen_base_titles and _ALBUM_TRACK_ALT_VARIANT_RE.search(t_title):
                        continue
                    seen_title_lyrics.add((base_title, lyrics_hash))
                    seen_base_titles.add(base_title)
                    deduped_count += 1
                if deduped_count >= 2:
                    eligible_keys.add(key)

        summary = {
            "total_completed_tracks": total_completed,
            "instrumental_tracks": instrumental_tracks,
            "lyrics_found": lyrics_found,
            "lyrics_synced": lyrics_synced,
            "lyrics_not_found": lyrics_not_found,
            "lyrics_error": lyrics_error,
            "lyrics_pending": lyrics_pending,
            "llm_analyzed": int(row["llm_analyzed"] or 0),
            "llm_pending": llm_pending,
            "llm_error": int(row["llm_error"] or 0),
            "total_topics": int(topics_count_row[0] or 0) if topics_count_row else 0,
            "macro_themes_populated": int(macro_pop_row[0] or 0) if macro_pop_row else 0,
            "albums_analyzed": albums_analyzed,
            "albums_eligible": len(eligible_keys),
            "fts5_available": _FTS5_AVAILABLE,
            "source_counts": source_counts,
            "language_counts": language_counts,
        }

    _lyrics_summary_cache["sig"] = sig
    _lyrics_summary_cache["summary"] = summary
    if use_stamp_cache:
        _lyrics_summary_cache["stamp"] = cur_stamp
        _lyrics_summary_cache["ts"] = now
    else:
        _lyrics_summary_cache["stamp"] = None
        _lyrics_summary_cache["ts"] = 0.0
    return dict(summary)


def fetch_tracks_for_lyrics_capture(
    limit: int = 500,
    include_not_found: bool = False,
    include_instrumental: bool = False,
    force: bool = False,
    track_ids: Optional[List[int]] = None,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Devuelve pistas completadas pendientes de captura de letras."""
    with get_db_connection(db_path) as conn:
        conditions = ["t.status = 'COMPLETED'"]
        params: List[Any] = []

        if track_ids:
            placeholders = ",".join("?" for _ in track_ids)
            conditions.append(f"t.id IN ({placeholders})")
            params.extend(int(tid) for tid in track_ids)
        else:
            if not include_instrumental:
                conditions.append("COALESCE(t.is_instrumental, 0) = 0")
                conditions.append("COALESCE(tl.lyrics_status, 'pending') != 'instrumental'")

            if not force:
                allowed = ["'pending'", "'error'"]
                if include_not_found:
                    allowed.append("'not_found'")
                conditions.append(f"COALESCE(tl.lyrics_status, 'pending') IN ({', '.join(allowed)})")
            # Proteger letras editadas/curadas manualmente frente a capturas masivas por lotes
            conditions.append("COALESCE(tl.source, '') NOT IN ('manual', 'manual_instrumental')")

        where_sql = " AND ".join(conditions)
        sql = f"""
            SELECT
                t.id,
                t.file_path,
                t.title,
                t.artist,
                t.album,
                t.is_instrumental,
                COALESCE(t.user_play_count, 0) AS user_play_count,
                t.scalar_metrics_json,
                COALESCE(tl.lyrics_status, 'pending') AS lyrics_status
            FROM tracks t
            LEFT JOIN track_lyrics tl ON tl.track_id = t.id
            WHERE {where_sql}
            ORDER BY COALESCE(t.user_play_count, 0) DESC, t.id ASC
            LIMIT ?;
        """
        params.append(max(1, int(limit)))
        rows = conn.execute(sql, params).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            try:
                sm = json.loads(item.pop("scalar_metrics_json") or "{}")
            except Exception:
                sm = {}
            item["duration_sec"] = float(sm.get("duration_sec") or 0.0)
            item["vocal_score"] = float(sm.get("vocal_score") or 0.0)
            out.append(item)
        # Priorizar pistas con más reproducciones y mayor presencia vocal estimada
        out.sort(
            key=lambda x: (
                -int(x.pop("user_play_count", 0) or 0),
                -float(x.get("vocal_score") or 0.0),
                int(x["id"]),
            )
        )
        return out


def save_track_lyrics_atomic(
    track_id: int,
    lyrics_status: str,
    source: str = "",
    language: str = "",
    is_synced: int = 0,
    plain_lyrics: str = "",
    synced_lrc: str = "",
    error_message: str = "",
    reset_llm: bool = True,
    db_path: Path = DB_PATH,
    title: Optional[str] = None,
    artist: Optional[str] = None,
    conn: Optional[sqlite3.Connection] = None,
    auto_commit: bool = True,
    refresh_counts: bool = True,
) -> None:
    """Guarda o actualiza la letra capturada de una canción e indexa en FTS5."""
    now_iso = datetime.now(timezone.utc).isoformat()
    plain_clean = (plain_lyrics or "").strip()
    synced_clean = (synced_lrc or "").strip()
    line_count = len([ln for ln in plain_clean.splitlines() if ln.strip()]) if plain_clean else 0
    has_lyrics = lyrics_status in ("found", "synced") and bool(plain_clean)

    def _exec(target_conn: sqlite3.Connection) -> None:
        if title is None or artist is None:
            t_row = target_conn.execute("SELECT title, artist FROM tracks WHERE id = ?;", (track_id,)).fetchone()
            if not t_row:
                return
            eff_title = str(t_row["title"] or "")
            eff_artist = str(t_row["artist"] or "")
        else:
            eff_title = str(title or "")
            eff_artist = str(artist or "")

        existing = target_conn.execute(
            "SELECT llm_status, plain_lyrics, summary, sub_topics_json, key_quote FROM track_lyrics WHERE track_id = ?;",
            (track_id,),
        ).fetchone()
        preserve_existing_llm = bool(
            existing
            and str(existing["llm_status"] or "") == "analyzed"
            and (not reset_llm or not str(existing["plain_lyrics"] or "").strip())
        )

        if preserve_existing_llm:
            next_llm_status = str(existing["llm_status"] or "analyzed")
        elif has_lyrics:
            next_llm_status = "pending" if reset_llm or not existing else str(existing["llm_status"] or "pending")
        else:
            next_llm_status = "skipped"

        should_clear_llm = 1 if (not preserve_existing_llm and (reset_llm or not has_lyrics)) else 0

        target_conn.execute(
            """
            INSERT INTO track_lyrics (
                track_id, lyrics_status, source, language, is_synced,
                plain_lyrics, synced_lrc, lyric_line_count, fetched_at,
                llm_status, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(track_id) DO UPDATE SET
                lyrics_status = excluded.lyrics_status,
                source = excluded.source,
                language = excluded.language,
                is_synced = excluded.is_synced,
                plain_lyrics = excluded.plain_lyrics,
                synced_lrc = excluded.synced_lrc,
                lyric_line_count = excluded.lyric_line_count,
                fetched_at = excluded.fetched_at,
                llm_status = CASE
                    WHEN ? THEN track_lyrics.llm_status
                    WHEN excluded.lyrics_status IN ('found', 'synced') THEN ?
                    ELSE 'skipped'
                END,
                llm_model = CASE WHEN ? = 1 THEN '' ELSE track_lyrics.llm_model END,
                macro_theme_id = CASE WHEN ? = 1 THEN NULL ELSE track_lyrics.macro_theme_id END,
                sub_topics_json = CASE WHEN ? = 1 THEN '[]' ELSE track_lyrics.sub_topics_json END,
                summary = CASE WHEN ? = 1 THEN '' ELSE track_lyrics.summary END,
                emotional_tone = CASE WHEN ? = 1 THEN '' ELSE track_lyrics.emotional_tone END,
                lyric_valence = CASE WHEN ? = 1 THEN NULL ELSE track_lyrics.lyric_valence END,
                poetic_density = CASE WHEN ? = 1 THEN NULL ELSE track_lyrics.poetic_density END,
                key_quote = CASE WHEN ? = 1 THEN '' ELSE track_lyrics.key_quote END,
                lyric_embedding_blob = CASE WHEN ? = 1 THEN NULL ELSE track_lyrics.lyric_embedding_blob END,
                lyric_chunks_json = CASE WHEN ? = 1 THEN '[]' ELSE track_lyrics.lyric_chunks_json END,
                lyric_chunks_embedding_blob = CASE WHEN ? = 1 THEN NULL ELSE track_lyrics.lyric_chunks_embedding_blob END,
                llm_analyzed_at = CASE WHEN ? = 1 THEN NULL ELSE track_lyrics.llm_analyzed_at END,
                error_message = excluded.error_message;
            """,
            (
                track_id,
                lyrics_status,
                source,
                language,
                int(is_synced),
                plain_clean,
                synced_clean,
                line_count,
                now_iso,
                next_llm_status,
                error_message,
                int(preserve_existing_llm),
                next_llm_status,
                should_clear_llm,
                should_clear_llm,
                should_clear_llm,
                should_clear_llm,
                should_clear_llm,
                should_clear_llm,
                should_clear_llm,
                should_clear_llm,
                should_clear_llm,
                should_clear_llm,
                should_clear_llm,
                should_clear_llm,
            ),
        )

        if should_clear_llm:
            old_topic_rows = target_conn.execute(
                "SELECT topic_id FROM track_lyric_topics WHERE track_id = ?;",
                (track_id,),
            ).fetchall()
            old_topic_ids = [int(r[0]) for r in old_topic_rows]
            if old_topic_ids:
                target_conn.execute("DELETE FROM track_lyric_topics WHERE track_id = ?;", (track_id,))
                for old_tid in old_topic_ids:
                    target_conn.execute(
                        "UPDATE lyric_topics SET track_count = (SELECT COUNT(*) FROM track_lyric_topics WHERE topic_id = ?) WHERE id = ?;",
                        (old_tid, old_tid),
                    )

        sub_topics_text = ""
        summary_text = ""
        quote_text = ""
        if existing and not should_clear_llm:
            summary_text = str(existing["summary"] or "")
            quote_text = str(existing["key_quote"] or "")
            try:
                sub_topics_text = " ".join(json.loads(existing["sub_topics_json"] or "[]"))
            except Exception:
                sub_topics_text = ""

        _sync_track_lyrics_fts(
            target_conn,
            track_id=track_id,
            title=eff_title,
            artist=eff_artist,
            plain_lyrics=plain_clean,
            summary=summary_text,
            sub_topics_text=sub_topics_text,
            key_quote=quote_text,
        )
        if refresh_counts:
            refresh_macro_theme_counts(target_conn)

    if conn is not None:
        _exec(conn)
        if auto_commit:
            conn.commit()
            invalidate_lyrics_summary_cache()
    else:
        def _write() -> None:
            with get_db_connection(db_path) as new_conn:
                try:
                    new_conn.execute("BEGIN IMMEDIATE;")
                    _exec(new_conn)
                    if auto_commit:
                        new_conn.commit()
                except Exception:
                    try:
                        new_conn.rollback()
                    except sqlite3.Error:
                        pass
                    raise

        _run_db_write_with_retry(_write)
        if auto_commit:
            invalidate_lyrics_summary_cache()


def save_track_lyrics_batch(items: List[Dict[str, Any]], db_path: Path = DB_PATH) -> None:
    """Persiste un lote de letras capturadas en una única transacción SQLite."""
    if not items:
        return

    def _write() -> None:
        with get_db_connection(db_path) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                for item in items:
                    save_track_lyrics_atomic(
                        track_id=int(item["track_id"]),
                        lyrics_status=str(item["lyrics_status"]),
                        source=str(item.get("source") or ""),
                        language=str(item.get("language") or ""),
                        is_synced=int(item.get("is_synced") or 0),
                        plain_lyrics=str(item.get("plain_lyrics") or ""),
                        synced_lrc=str(item.get("synced_lrc") or ""),
                        error_message=str(item.get("error_message") or ""),
                        reset_llm=bool(item.get("reset_llm", True)),
                        db_path=db_path,
                        title=item.get("title"),
                        artist=item.get("artist"),
                        conn=conn,
                        auto_commit=False,
                        refresh_counts=False,
                    )
                refresh_macro_theme_counts(conn)
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    _run_db_write_with_retry(_write)
    invalidate_lyrics_summary_cache()


def _parse_clean_subgenres_json(raw_val: Any) -> List[str]:
    """Parsea clean_subgenres_json de SQLite en una lista limpia de cadenas."""
    if not raw_val or raw_val == "[]":
        return []
    try:
        parsed = json.loads(raw_val) if isinstance(raw_val, str) else raw_val
        if isinstance(parsed, list):
            return [str(s).strip() for s in parsed if str(s).strip()]
    except Exception:
        pass
    return []


def fetch_tracks_for_lyrics_llm(
    limit: int = 500,
    force: bool = False,
    track_ids: Optional[List[int]] = None,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Devuelve pistas con letra disponible listas para extracción temática con LLM."""
    with get_db_connection(db_path) as conn:
        conditions = [
            "t.status = 'COMPLETED'",
            "tl.lyrics_status IN ('found', 'synced')",
            "LENGTH(TRIM(COALESCE(tl.plain_lyrics, ''))) > 15",
        ]
        params: List[Any] = []

        if track_ids:
            placeholders = ",".join("?" for _ in track_ids)
            conditions.append(f"t.id IN ({placeholders})")
            params.extend(int(tid) for tid in track_ids)
        elif not force:
            conditions.append("COALESCE(tl.llm_status, 'pending') IN ('pending', 'error')")

        where_sql = " AND ".join(conditions)
        sql = f"""
            SELECT
                t.id,
                t.title,
                t.artist,
                t.album,
                t.genre,
                COALESCE(t.macro_genre_id, 0) AS macro_genre_id,
                COALESCE(t.macro_genre, '') AS macro_genre,
                COALESCE(t.clean_subgenres_json, '[]') AS clean_subgenres_json,
                t.year,
                tl.language,
                tl.plain_lyrics,
                tl.llm_status
            FROM tracks t
            JOIN track_lyrics tl ON tl.track_id = t.id
            WHERE {where_sql}
            ORDER BY COALESCE(t.user_play_count, 0) DESC, t.id ASC
            LIMIT ?;
        """
        params.append(max(1, int(limit)))
        rows = conn.execute(sql, params).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["macro_genre_id"] = int(item.get("macro_genre_id") or 0)
            item["macro_genre"] = str(item.get("macro_genre") or "")
            item["clean_subgenres"] = _parse_clean_subgenres_json(item.pop("clean_subgenres_json", None))
            out.append(item)
        if out:
            ctx_map = fetch_album_context_map_for_tracks(
                [int(it["id"]) for it in out],
                db_path=db_path,
            )
            for it in out:
                ctx = ctx_map.get(int(it["id"]))
                if ctx:
                    it["album_context"] = ctx
        return out


def fetch_album_context_map_for_tracks(
    track_ids: Sequence[int],
    db_path: Path = DB_PATH,
) -> Dict[int, Dict[str, Any]]:
    """Obtiene en lote el perfil conceptual del álbum analizado para cada pista."""
    clean_ids = sorted({int(tid) for tid in (track_ids or []) if int(tid or 0) > 0})
    if not clean_ids:
        return {}
    result: Dict[int, Dict[str, Any]] = {}
    chunk_size = 450
    try:
        with get_db_connection(db_path) as conn:
            for start in range(0, len(clean_ids), chunk_size):
                chunk = clean_ids[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"""
                    SELECT
                        alt.track_id,
                        la.id AS album_id,
                        la.album_name,
                        la.artist_name,
                        la.year,
                        la.concept_summary,
                        la.narrative_arc,
                        la.recurring_motifs_json,
                        la.track_count,
                        alt.track_order,
                        alt.role_in_album
                    FROM album_lyric_tracks alt
                    JOIN lyric_albums la ON la.id = alt.album_id
                    WHERE alt.track_id IN ({placeholders})
                      AND la.llm_status = 'analyzed';
                    """,
                    chunk,
                ).fetchall()
                for r in rows:
                    tid = int(r["track_id"])
                    if tid in result:
                        continue
                    try:
                        motifs = [str(m) for m in json.loads(r["recurring_motifs_json"] or "[]")]
                    except Exception:
                        motifs = []
                    result[tid] = {
                        "album_id": int(r["album_id"]),
                        "album_name": str(r["album_name"] or ""),
                        "artist_name": str(r["artist_name"] or ""),
                        "year": r["year"],
                        "concept_summary": str(r["concept_summary"] or ""),
                        "narrative_arc": str(r["narrative_arc"] or ""),
                        "recurring_motifs": motifs,
                        "track_count": int(r["track_count"] or 0),
                        "track_order": int(r["track_order"] or 0),
                        "role_in_album": str(r["role_in_album"] or ""),
                    }
    except sqlite3.OperationalError:
        return {}
    return result


def save_track_lyrics_llm_atomic(
    track_id: int,
    llm_model: str,
    macro_theme_id: Optional[int],
    sub_topics: List[str],
    summary: str,
    emotional_tone: str,
    lyric_valence: float,
    poetic_density: float,
    key_quote: str = "",
    embedding: Optional[Union[List[float], np.ndarray]] = None,
    llm_status: str = "analyzed",
    error_message: str = "",
    db_path: Path = DB_PATH,
    title: Optional[str] = None,
    artist: Optional[str] = None,
    plain_lyrics: Optional[str] = None,
    conn: Optional[sqlite3.Connection] = None,
    auto_commit: bool = True,
    refresh_counts: bool = True,
    lyric_chunks: Optional[Sequence[str]] = None,
    chunk_embeddings: Optional[np.ndarray] = None,
) -> None:
    """Persiste el análisis temático/semántico del LLM y actualiza FTS5 y contadores."""
    now_iso = datetime.now(timezone.utc).isoformat()
    emb_blob: Optional[bytes] = None
    if embedding is not None:
        arr = np.asarray(embedding, dtype=np.float32).ravel()
        if arr.size > 0:
            emb_blob = arr.tobytes()

    chunks_clean = [str(c).strip() for c in (lyric_chunks or []) if str(c).strip()]
    chunks_json_str = json.dumps(chunks_clean, ensure_ascii=False) if chunks_clean else "[]"
    chunks_blob: Optional[bytes] = None
    if chunks_clean and chunk_embeddings is not None:
        c_arr = np.asarray(chunk_embeddings, dtype=np.float16)
        if c_arr.ndim == 2 and c_arr.shape[0] == len(chunks_clean) and c_arr.shape[1] > 0:
            chunks_blob = np.ascontiguousarray(c_arr, dtype=np.float16).tobytes()

    sub_clean = [str(s).strip() for s in (sub_topics or []) if str(s).strip()][:6]
    sub_json = json.dumps(sub_clean, ensure_ascii=False)

    val_clamped = float(max(-1.0, min(1.0, lyric_valence)))
    poetic_clamped = float(max(0.0, min(1.0, poetic_density)))

    def _exec(target_conn: sqlite3.Connection) -> None:
        if title is None or artist is None:
            t_row = target_conn.execute("SELECT title, artist FROM tracks WHERE id = ?;", (track_id,)).fetchone()
            if not t_row:
                return
            eff_title = str(t_row["title"] or "")
            eff_artist = str(t_row["artist"] or "")
        else:
            eff_title = str(title or "")
            eff_artist = str(artist or "")

        if plain_lyrics is None:
            tl_row = target_conn.execute("SELECT plain_lyrics FROM track_lyrics WHERE track_id = ?;", (track_id,)).fetchone()
            if not tl_row:
                return
            eff_plain = str(tl_row["plain_lyrics"] or "")
        else:
            eff_plain = str(plain_lyrics or "")

        cur = target_conn.execute(
            """
            UPDATE track_lyrics
            SET llm_status = ?,
                llm_model = ?,
                macro_theme_id = ?,
                sub_topics_json = ?,
                summary = ?,
                emotional_tone = ?,
                lyric_valence = ?,
                poetic_density = ?,
                key_quote = ?,
                lyric_embedding_blob = ?,
                lyric_chunks_json = ?,
                lyric_chunks_embedding_blob = ?,
                llm_analyzed_at = ?,
                error_message = ?
            WHERE track_id = ?;
            """,
            (
                llm_status,
                llm_model,
                macro_theme_id,
                sub_json,
                (summary or "").strip(),
                (emotional_tone or "").strip(),
                val_clamped,
                poetic_clamped,
                (key_quote or "").strip(),
                emb_blob,
                chunks_json_str,
                chunks_blob,
                now_iso,
                error_message,
                track_id,
            ),
        )
        if cur.rowcount == 0:
            return
        _sync_track_lyrics_fts(
            target_conn,
            track_id=track_id,
            title=eff_title,
            artist=eff_artist,
            plain_lyrics=eff_plain,
            summary=(summary or "").strip(),
            sub_topics_text=" | ".join(sub_clean),
            key_quote=(key_quote or "").strip(),
        )
        if refresh_counts:
            refresh_macro_theme_counts(target_conn)

    if conn is not None:
        _exec(conn)
        if auto_commit:
            conn.commit()
            invalidate_lyrics_summary_cache()
    else:
        def _write() -> None:
            with get_db_connection(db_path) as new_conn:
                try:
                    new_conn.execute("BEGIN IMMEDIATE;")
                    _exec(new_conn)
                    if auto_commit:
                        new_conn.commit()
                except Exception:
                    try:
                        new_conn.rollback()
                    except sqlite3.Error:
                        pass
                    raise

        _run_db_write_with_retry(_write)
        if auto_commit:
            invalidate_lyrics_summary_cache()


def save_track_lyrics_llm_batch(items: List[Dict[str, Any]], db_path: Path = DB_PATH) -> None:
    """Persiste un lote de resultados LLM en una única transacción SQLite."""
    if not items:
        return

    def _write() -> None:
        with get_db_connection(db_path) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                for item in items:
                    save_track_lyrics_llm_atomic(
                        track_id=int(item["track_id"]),
                        llm_model=str(item.get("llm_model") or ""),
                        macro_theme_id=item.get("macro_theme_id"),
                        sub_topics=list(item.get("sub_topics") or []),
                        summary=str(item.get("summary") or ""),
                        emotional_tone=str(item.get("emotional_tone") or ""),
                        lyric_valence=float(item.get("lyric_valence") or 0.0),
                        poetic_density=float(item.get("poetic_density") or 0.0),
                        key_quote=str(item.get("key_quote") or ""),
                        embedding=item.get("embedding"),
                        llm_status=str(item.get("llm_status") or "analyzed"),
                        error_message=str(item.get("error_message") or ""),
                        db_path=db_path,
                        title=item.get("title"),
                        artist=item.get("artist"),
                        plain_lyrics=item.get("plain_lyrics"),
                        conn=conn,
                        auto_commit=False,
                        refresh_counts=False,
                        lyric_chunks=item.get("lyric_chunks"),
                        chunk_embeddings=item.get("chunk_embeddings"),
                    )
                refresh_macro_theme_counts(conn)
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    _run_db_write_with_retry(_write)
    invalidate_lyrics_summary_cache()


def assign_single_track_to_existing_topics(
    track_id: int,
    macro_theme_id: Optional[int],
    sub_topics: List[str],
    db_path: Path = DB_PATH,
) -> bool:
    """Asigna incrementalmente los sub-temas de una sola pista contra lyric_topics sin recalcular toda la BD."""
    now_iso = datetime.now(timezone.utc).isoformat()
    macro_name = (
        next((t["name"] for t in CANONICAL_LYRIC_MACRO_THEMES if t["id"] == macro_theme_id), "General")
        if macro_theme_id
        else "General"
    )

    def _write() -> bool:
        with get_db_connection(db_path) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                cnt_row = conn.execute("SELECT COUNT(*) FROM lyric_topics;").fetchone()
                if not cnt_row or int(cnt_row[0] or 0) == 0:
                    conn.rollback()
                    return False

                old_rows = conn.execute(
                    "SELECT topic_id FROM track_lyric_topics WHERE track_id = ?;",
                    (track_id,),
                ).fetchall()
                affected_topic_ids = {int(r[0]) for r in old_rows}
                conn.execute("DELETE FROM track_lyric_topics WHERE track_id = ?;", (track_id,))

                for raw in (sub_topics or []):
                    clean_raw = str(raw).strip()[:60]
                    if len(clean_raw) < 2:
                        continue
                    norm = _normalize_topic_name(clean_raw)
                    if not norm:
                        continue

                    topic_row = conn.execute(
                        """
                        SELECT id
                        FROM lyric_topics
                        WHERE normalized_name = ? OR LOWER(name) = LOWER(?)
                        ORDER BY CASE WHEN macro_theme_id = ? THEN 0 ELSE 1 END ASC, track_count DESC, id ASC
                        LIMIT 1;
                        """,
                        (norm, clean_raw, macro_theme_id),
                    ).fetchone()

                    if topic_row:
                        topic_id = int(topic_row["id"])
                    else:
                        desc = f"Sub-tema agrupado dentro de {macro_name}."
                        kw_json = json.dumps([clean_raw], ensure_ascii=False)
                        cur = conn.execute(
                            """
                            INSERT INTO lyric_topics (
                                name, normalized_name, macro_theme_id, description,
                                keywords_json, centroid_embedding_blob, track_count, created_at
                            ) VALUES (?, ?, ?, ?, ?, NULL, 0, ?)
                            ON CONFLICT(name) DO NOTHING;
                            """,
                            (clean_raw, norm, macro_theme_id, desc, kw_json, now_iso),
                        )
                        if cur.lastrowid and cur.rowcount > 0:
                            topic_id = int(cur.lastrowid)
                        else:
                            ex_row = conn.execute("SELECT id FROM lyric_topics WHERE name = ?;", (clean_raw,)).fetchone()
                            if not ex_row:
                                continue
                            topic_id = int(ex_row["id"])

                    conn.execute(
                        """
                        INSERT OR IGNORE INTO track_lyric_topics (track_id, topic_id, confidence)
                        VALUES (?, ?, 1.0);
                        """,
                        (track_id, topic_id),
                    )
                    affected_topic_ids.add(topic_id)

                for tid in affected_topic_ids:
                    conn.execute(
                        "UPDATE lyric_topics SET track_count = (SELECT COUNT(*) FROM track_lyric_topics WHERE topic_id = ?) WHERE id = ?;",
                        (tid, tid),
                    )
                conn.commit()
                return True
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    assigned = _run_db_write_with_retry(_write)
    if assigned:
        invalidate_lyrics_summary_cache()
    return assigned


def replace_clustered_lyric_topics(clusters: List[Dict[str, Any]], db_path: Path = DB_PATH) -> int:
    """Reemplaza la jerarquía de sub-temas agrupados y sus relaciones N:M de forma atómica."""
    now_iso = datetime.now(timezone.utc).isoformat()

    def _write() -> int:
        with get_db_connection(db_path) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute("DELETE FROM track_lyric_topics;")
                conn.execute("DELETE FROM lyric_topics;")

                inserted_topics = 0
                for cluster in clusters:
                    name = str(cluster.get("name") or "").strip()
                    if not name:
                        continue
                    normalized_name = str(cluster.get("normalized_name") or name.lower()).strip()
                    macro_theme_id = cluster.get("macro_theme_id")
                    description = str(cluster.get("description") or "").strip()
                    keywords = cluster.get("keywords") or []
                    keywords_json = json.dumps([str(k) for k in keywords[:12]], ensure_ascii=False)
                    centroid = cluster.get("centroid_embedding")
                    centroid_blob = (
                        np.asarray(centroid, dtype=np.float32).ravel().tobytes()
                        if centroid is not None and len(centroid) > 0
                        else None
                    )
                    assignments = cluster.get("track_assignments") or []

                    cur = conn.execute(
                        """
                        INSERT INTO lyric_topics (
                            name, normalized_name, macro_theme_id, description,
                            keywords_json, centroid_embedding_blob, track_count, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            name,
                            normalized_name,
                            macro_theme_id,
                            description,
                            keywords_json,
                            centroid_blob,
                            len({int(tid) for tid, _ in assignments}),
                            now_iso,
                        ),
                    )
                    topic_id = int(cur.lastrowid)
                    inserted_topics += 1

                    seen_tracks: Dict[int, float] = {}
                    for tid, conf in assignments:
                        tid_int = int(tid)
                        conf_f = float(conf)
                        if tid_int not in seen_tracks or conf_f > seen_tracks[tid_int]:
                            seen_tracks[tid_int] = conf_f

                    for tid_int, conf_f in seen_tracks.items():
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO track_lyric_topics (track_id, topic_id, confidence)
                            VALUES (?, ?, ?);
                            """,
                            (tid_int, topic_id, conf_f),
                        )

                    conn.execute(
                        "UPDATE lyric_topics SET track_count = (SELECT COUNT(*) FROM track_lyric_topics WHERE topic_id = ?) WHERE id = ?;",
                        (topic_id, topic_id),
                    )

                refresh_macro_theme_counts(conn)
                conn.commit()
                return inserted_topics
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    inserted_topics = _run_db_write_with_retry(_write)
    invalidate_lyrics_summary_cache()
    return inserted_topics


def _fetch_album_profile_for_track_conn(conn: sqlite3.Connection, track_id: int) -> Optional[Dict[str, Any]]:
    """Obtiene el perfil temático del álbum asociado a una pista (si existe)."""
    try:
        row = conn.execute(
            """
            SELECT
                la.id AS album_id,
                la.album_name,
                la.artist_name,
                la.year,
                la.macro_theme_id,
                lmt1.name AS macro_theme_name,
                lmt1.color_hex AS macro_theme_color,
                la.secondary_macro_theme_id,
                lmt2.name AS secondary_macro_theme_name,
                la.sub_topics_json,
                la.concept_summary,
                la.narrative_arc,
                la.emotional_progression,
                la.recurring_motifs_json,
                la.dominant_tone,
                la.album_valence,
                la.cohesion_score,
                la.track_count,
                alt.track_order,
                alt.role_in_album
            FROM album_lyric_tracks alt
            JOIN lyric_albums la ON la.id = alt.album_id
            LEFT JOIN lyric_macro_themes lmt1 ON lmt1.id = la.macro_theme_id
            LEFT JOIN lyric_macro_themes lmt2 ON lmt2.id = la.secondary_macro_theme_id
            WHERE alt.track_id = ?
              AND la.llm_status = 'analyzed'
            LIMIT 1;
            """,
            (track_id,),
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    if not row:
        return None
    try:
        sub_topics = [str(s) for s in json.loads(row["sub_topics_json"] or "[]")]
    except Exception:
        sub_topics = []
    try:
        motifs = [str(m) for m in json.loads(row["recurring_motifs_json"] or "[]")]
    except Exception:
        motifs = []
    return {
        "album_id": int(row["album_id"]),
        "album_name": str(row["album_name"] or ""),
        "artist_name": str(row["artist_name"] or ""),
        "year": row["year"],
        "macro_theme_id": row["macro_theme_id"],
        "macro_theme_name": row["macro_theme_name"],
        "macro_theme_color": row["macro_theme_color"],
        "secondary_macro_theme_id": row["secondary_macro_theme_id"],
        "secondary_macro_theme_name": row["secondary_macro_theme_name"],
        "sub_topics": sub_topics,
        "concept_summary": str(row["concept_summary"] or ""),
        "narrative_arc": str(row["narrative_arc"] or ""),
        "emotional_progression": str(row["emotional_progression"] or ""),
        "recurring_motifs": motifs,
        "dominant_tone": str(row["dominant_tone"] or ""),
        "album_valence": float(row["album_valence"]) if row["album_valence"] is not None else None,
        "cohesion_score": float(row["cohesion_score"]) if row["cohesion_score"] is not None else None,
        "track_count": int(row["track_count"] or 0),
        "track_order": int(row["track_order"] or 0),
        "role_in_album": str(row["role_in_album"] or ""),
    }


def fetch_track_lyrics_detail(track_id: int, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    """Obtiene la letra completa, .LRC, análisis LLM y temas canónicos de una pista."""
    with get_db_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                tl.*,
                t.is_instrumental,
                COALESCE(t.genre, '') AS track_genre,
                COALESCE(t.macro_genre_id, 0) AS macro_genre_id,
                COALESCE(t.macro_genre, '') AS macro_genre,
                COALESCE(t.clean_subgenres_json, '[]') AS clean_subgenres_json,
                lmt.slug AS macro_theme_slug,
                lmt.name AS macro_theme_name,
                lmt.color_hex AS macro_theme_color
            FROM tracks t
            LEFT JOIN track_lyrics tl ON tl.track_id = t.id
            LEFT JOIN lyric_macro_themes lmt ON lmt.id = tl.macro_theme_id
            WHERE t.id = ?;
            """,
            (track_id,),
        ).fetchone()
        if not row:
            return None

        album_profile = _fetch_album_profile_for_track_conn(conn, track_id)
        track_genre = str(row["track_genre"] or "")
        macro_genre_id = int(row["macro_genre_id"] or 0)
        macro_genre = str(row["macro_genre"] or "")
        clean_subgenres = _parse_clean_subgenres_json(row["clean_subgenres_json"])

        if row["track_id"] is None:
            status = "instrumental" if int(row["is_instrumental"] or 0) == 1 else "pending"
            return {
                "track_id": track_id,
                "genre": track_genre,
                "macro_genre_id": macro_genre_id,
                "macro_genre": macro_genre,
                "clean_subgenres": clean_subgenres,
                "lyrics_status": status,
                "source": "instrumental_dsp" if status == "instrumental" else "",
                "language": "",
                "is_synced": False,
                "plain_lyrics": "",
                "synced_lrc": "",
                "lyric_line_count": 0,
                "fetched_at": None,
                "llm_status": "skipped" if status == "instrumental" else "pending",
                "llm_model": "",
                "macro_theme_id": None,
                "macro_theme_name": None,
                "macro_theme_slug": None,
                "macro_theme_color": None,
                "sub_topics": [],
                "clustered_topics": [],
                "summary": "",
                "emotional_tone": "",
                "lyric_valence": None,
                "poetic_density": None,
                "key_quote": "",
                "llm_analyzed_at": None,
                "error_message": "",
                "album_profile": album_profile,
            }

        topic_rows = conn.execute(
            """
            SELECT lt.id, lt.name, lt.macro_theme_id, tlt.confidence
            FROM track_lyric_topics tlt
            JOIN lyric_topics lt ON lt.id = tlt.topic_id
            WHERE tlt.track_id = ?
            ORDER BY tlt.confidence DESC, lt.track_count DESC;
            """,
            (track_id,),
        ).fetchall()

        try:
            sub_topics = json.loads(row["sub_topics_json"] or "[]")
        except Exception:
            sub_topics = []

        return {
            "track_id": int(row["track_id"]),
            "genre": track_genre,
            "macro_genre_id": macro_genre_id,
            "macro_genre": macro_genre,
            "clean_subgenres": clean_subgenres,
            "lyrics_status": str(row["lyrics_status"] or "pending"),
            "source": str(row["source"] or ""),
            "language": str(row["language"] or ""),
            "is_synced": bool(int(row["is_synced"] or 0)),
            "plain_lyrics": str(row["plain_lyrics"] or ""),
            "synced_lrc": str(row["synced_lrc"] or ""),
            "lyric_line_count": int(row["lyric_line_count"] or 0),
            "fetched_at": row["fetched_at"],
            "llm_status": str(row["llm_status"] or "pending"),
            "llm_model": str(row["llm_model"] or ""),
            "macro_theme_id": row["macro_theme_id"],
            "macro_theme_name": row["macro_theme_name"],
            "macro_theme_slug": row["macro_theme_slug"],
            "macro_theme_color": row["macro_theme_color"],
            "sub_topics": [str(s) for s in sub_topics],
            "clustered_topics": [
                {
                    "id": int(tr["id"]),
                    "name": str(tr["name"]),
                    "macro_theme_id": tr["macro_theme_id"],
                    "confidence": float(tr["confidence"] or 1.0),
                }
                for tr in topic_rows
            ],
            "summary": str(row["summary"] or ""),
            "emotional_tone": str(row["emotional_tone"] or ""),
            "lyric_valence": float(row["lyric_valence"]) if row["lyric_valence"] is not None else None,
            "poetic_density": float(row["poetic_density"]) if row["poetic_density"] is not None else None,
            "key_quote": str(row["key_quote"] or ""),
            "llm_analyzed_at": row["llm_analyzed_at"],
            "error_message": str(row["error_message"] or ""),
            "album_profile": album_profile,
        }


def _compute_album_tracks_signature(tracks: List[Dict[str, Any]]) -> str:
    """Hash determinista de las pistas y letras que componen un álbum para detectar actualizaciones."""
    parts = [
        f"{int(t['id'])}:{len(str(t.get('plain_lyrics') or '').strip())}"
        for t in sorted(tracks, key=lambda item: int(item["id"]))
    ]
    return hashlib.blake2b("|".join(parts).encode("utf-8"), digest_size=16).hexdigest()


_ALBUM_TRACK_INST_RE = re.compile(
    r"(?:[\(\[\-]\s*(?:instrumental(?:\s+version|\s+mix|\s+edit)?|score|karaoke|backing\s+track)\b)",
    re.IGNORECASE,
)
_ALBUM_TRACK_VARIANT_STRIP_RE = re.compile(
    r"\s*(?:[\(\[](?:feat\.?|ft\.?|with|(?:\d{4}\s+)?remaster(?:ed)?(?:\s*\d{4})?|radio\s*edit|album\s*version|explicit|clean|live|bonus\s*track|demo(?:\s+version)?|score|instrumental(?:\s+version|\s+mix|\s+edit)?|alternate(?:\s+version)?)[^\)\]]*[\)\]]"
    r"|-\s*(?:\d{4}\s+)?remaster(?:ed)?(?:\s*\d{4})?\b.*$)",
    re.IGNORECASE,
)
_ALBUM_TRACK_ALT_VARIANT_RE = re.compile(
    r"[\(\[](?:score|instrumental|demo|live|radio\s*edit|alternate)",
    re.IGNORECASE,
)


def _parse_disc_and_track_num_from_filename(file_name: str) -> Tuple[int, int]:
    """Extrae (disc_num, track_num) del nombre de fichero cuando no hay tags cacheados."""
    disc_num = 1
    track_num = 9999
    fname = (file_name or "").strip()
    m = re.match(r"^(?:(\d{1,2})\s*[-–.]\s*)?(\d{1,3})\s*[-–._\s]", fname)
    if m:
        if m.group(1) and m.group(1).isdigit():
            disc_num = max(1, int(m.group(1)))
        if m.group(2) and m.group(2).isdigit():
            track_num = int(m.group(2))
    return (disc_num, track_num)


def _read_disc_and_track_num_from_audio_file(file_path: str) -> Optional[Tuple[int, int]]:
    """Lee (disc_num, track_num) desde los tags del archivo en disco; None si no existe tracknumber válido."""
    fp = (file_path or "").strip()
    if not fp:
        return None
    try:
        p = Path(fp)
        if not p.is_file():
            return None
        import mutagen

        audio = mutagen.File(str(p), easy=True)
        if audio is not None and getattr(audio, "tags", None):
            disc_num = 1
            raw_dn = audio.tags.get("discnumber")
            if raw_dn:
                dn_str = str(raw_dn[0] if isinstance(raw_dn, list) else raw_dn).split("/")[0].strip()
                if dn_str.isdigit() and int(dn_str) > 0:
                    disc_num = int(dn_str)
            raw_tn = audio.tags.get("tracknumber")
            if raw_tn:
                tn_str = str(raw_tn[0] if isinstance(raw_tn, list) else raw_tn).split("/")[0].strip()
                if tn_str.isdigit() and int(tn_str) > 0:
                    return (disc_num, int(tn_str))
    except Exception:
        pass
    return None


def _read_disc_and_track_num(file_path: str, file_name: str) -> Tuple[int, int]:
    """Lee (disc_num, track_num) de los tags del archivo de audio con fallback al nombre de fichero."""
    from_tags = _read_disc_and_track_num_from_audio_file(file_path)
    if from_tags is not None:
        return from_tags
    return _parse_disc_and_track_num_from_filename(file_name)


def save_track_disc_and_track_numbers(
    updates: List[Tuple[int, int, int]],
    db_path: Path = DB_PATH,
) -> None:
    """Persiste (disc_number, track_number) cacheados por track_id en SQLite."""
    if not updates:
        return
    try:
        with get_db_connection(db_path) as conn:
            conn.executemany(
                "UPDATE tracks SET disc_number = ?, track_number = ? WHERE id = ?;",
                [(int(dn), int(tn), int(tid)) for tid, dn, tn in updates],
            )
            conn.commit()
    except sqlite3.OperationalError:
        pass


def resolve_album_track_order_from_tags(
    tracks: List[Dict[str, Any]],
    db_path: Path = DB_PATH,
    max_workers: int = 6,
) -> List[Dict[str, Any]]:
    """Resuelve el orden real de pistas (disc_num, track_num) para un solo álbum con caché SQLite."""
    if not tracks:
        return tracks

    to_read: List[Dict[str, Any]] = []
    for tr in tracks:
        cached_tn = tr.get("cached_track_number")
        cached_dn = tr.get("cached_disc_number")
        if isinstance(cached_tn, int) and 0 < cached_tn < 9999:
            tr["disc_num"] = int(cached_dn) if isinstance(cached_dn, int) and cached_dn > 0 else 1
            tr["track_num"] = int(cached_tn)
        elif str(tr.get("file_path") or "").strip():
            to_read.append(tr)
        else:
            dn, tn = _parse_disc_and_track_num_from_filename(str(tr.get("file_name") or ""))
            tr["disc_num"] = dn
            tr["track_num"] = tn

    db_updates: List[Tuple[int, int, int]] = []
    if len(to_read) == 1:
        tag_results = [_read_disc_and_track_num_from_audio_file(str(to_read[0].get("file_path") or ""))]
    elif len(to_read) > 1:
        workers = max(1, min(int(max_workers), len(to_read)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tag_results = list(
                pool.map(
                    lambda tr: _read_disc_and_track_num_from_audio_file(str(tr.get("file_path") or "")),
                    to_read,
                )
            )
    else:
        tag_results = []

    for tr, tag_res in zip(to_read, tag_results):
        if tag_res is not None:
            dn, tn = tag_res
            tr["disc_num"] = dn
            tr["track_num"] = tn
            tr["cached_disc_number"] = dn
            tr["cached_track_number"] = tn
            if tr.get("id") is not None:
                db_updates.append((int(tr["id"]), dn, tn))
        else:
            dn, tn = _parse_disc_and_track_num_from_filename(str(tr.get("file_name") or ""))
            tr["disc_num"] = dn
            tr["track_num"] = tn

    if db_updates:
        save_track_disc_and_track_numbers(db_updates, db_path=db_path)

    tracks.sort(key=lambda item: (int(item.get("disc_num") or 1), int(item.get("track_num") or 9999), int(item["id"])))
    return tracks


def fetch_albums_for_lyrics_llm(
    limit: int = 200,
    force: bool = False,
    artist: Optional[str] = None,
    album: Optional[str] = None,
    album_id: Optional[int] = None,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Agrupa pistas con letra por álbum elegible (>= 2 pistas) para análisis holístico de álbum (solo SQLite)."""
    target_artist_norm = _normalize_topic_name(artist) if artist else None
    target_album_norm = _normalize_topic_name(album) if album else None

    with get_db_connection(db_path) as conn:
        if album_id is not None:
            alb_row = conn.execute(
                "SELECT artist_norm, album_norm FROM lyric_albums WHERE id = ?;",
                (int(album_id),),
            ).fetchone()
            if not alb_row:
                return []
            target_artist_norm = str(alb_row["artist_norm"] or "")
            target_album_norm = str(alb_row["album_norm"] or "")

        track_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(tracks);").fetchall()}
        disc_select = "t.disc_number" if "disc_number" in track_cols else "NULL AS disc_number"
        track_select = "t.track_number" if "track_number" in track_cols else "NULL AS track_number"

        rows = conn.execute(
            f"""
            SELECT
                t.id,
                t.file_path,
                t.file_name,
                t.title,
                t.artist,
                t.album,
                t.genre,
                COALESCE(t.macro_genre_id, 0) AS macro_genre_id,
                COALESCE(t.macro_genre, '') AS macro_genre,
                COALESCE(t.clean_subgenres_json, '[]') AS clean_subgenres_json,
                t.year,
                {disc_select},
                {track_select},
                t.camelot_code,
                t.scalar_metrics_json,
                COALESCE(t.user_play_count, 0) AS user_play_count,
                tl.language,
                tl.plain_lyrics,
                tl.summary AS track_summary,
                tl.macro_theme_id AS track_macro_theme_id
            FROM tracks t
            JOIN track_lyrics tl ON tl.track_id = t.id
            WHERE t.status = 'COMPLETED'
              AND tl.lyrics_status IN ('found', 'synced')
              AND LENGTH(TRIM(COALESCE(tl.plain_lyrics, ''))) > 15
              AND TRIM(COALESCE(t.album, '')) != ''
            ORDER BY t.file_name ASC, t.id ASC;
            """
        ).fetchall()

        existing_sigs: Dict[Tuple[str, str], Tuple[int, str, str]] = {}
        linked_by_album: Dict[int, set[int]] = {}
        try:
            for er in conn.execute("SELECT id, artist_norm, album_norm, llm_status, tracks_signature FROM lyric_albums;"):
                existing_sigs[(str(er["artist_norm"]), str(er["album_norm"]))] = (
                    int(er["id"]),
                    str(er["llm_status"] or ""),
                    str(er["tracks_signature"] or ""),
                )
        except sqlite3.OperationalError:
            pass
        try:
            for lr in conn.execute("SELECT album_id, track_id FROM album_lyric_tracks;"):
                linked_by_album.setdefault(int(lr["album_id"]), set()).add(int(lr["track_id"]))
        except sqlite3.OperationalError:
            pass

    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        a_raw = str(r["artist"] or "").strip()
        alb_raw = str(r["album"] or "").strip()
        t_title = str(r["title"] or "").strip()
        if not is_eligible_album_group(a_raw, alb_raw):
            continue
        if "vocal" not in t_title.lower() and _ALBUM_TRACK_INST_RE.search(t_title):
            continue
        key = normalize_album_group_key(a_raw, alb_raw)
        if target_artist_norm and key[0] != target_artist_norm:
            continue
        if target_album_norm and key[1] != target_album_norm:
            continue

        try:
            sm = json.loads(r["scalar_metrics_json"] or "{}")
        except Exception:
            sm = {}

        bucket = grouped.setdefault(
            key,
            {
                "artist_norm": key[0],
                "album_norm": key[1],
                "artist_counts": {},
                "album_counts": {},
                "year_counts": {},
                "genre_counts": {},
                "macro_genre_counts": {},
                "clean_subgenres": [],
                "play_score": 0,
                "tracks": [],
            },
        )
        bucket["artist_counts"][a_raw] = bucket["artist_counts"].get(a_raw, 0) + 1
        bucket["album_counts"][alb_raw] = bucket["album_counts"].get(alb_raw, 0) + 1
        yr = r["year"]
        if yr:
            try:
                yi = int(yr)
                if 1900 <= yi <= 2100:
                    bucket["year_counts"][yi] = bucket["year_counts"].get(yi, 0) + 1
            except Exception:
                pass
        gn = str(r["genre"] or "").strip()
        if gn:
            bucket["genre_counts"][gn] = bucket["genre_counts"].get(gn, 0) + 1
        mg_id = int(r["macro_genre_id"] or 0)
        mg_name = str(r["macro_genre"] or "").strip()
        clean_subs = _parse_clean_subgenres_json(r["clean_subgenres_json"])
        if mg_id > 0 and mg_name:
            mg_k = (mg_id, mg_name)
            bucket["macro_genre_counts"][mg_k] = bucket["macro_genre_counts"].get(mg_k, 0) + 1
        for sg in clean_subs:
            if sg not in bucket["clean_subgenres"]:
                bucket["clean_subgenres"].append(sg)
        bucket["play_score"] += int(r["user_play_count"] or 0)

        raw_dn = r["disc_number"]
        raw_tn = r["track_number"]
        cached_dn = int(raw_dn) if raw_dn is not None and int(raw_dn) > 0 else None
        cached_tn = int(raw_tn) if raw_tn is not None and 0 < int(raw_tn) < 9999 else None

        bucket["tracks"].append(
            {
                "id": int(r["id"]),
                "file_path": str(r["file_path"] or ""),
                "file_name": str(r["file_name"] or ""),
                "title": t_title,
                "artist": a_raw,
                "album": alb_raw,
                "genre": gn,
                "macro_genre_id": mg_id,
                "macro_genre": mg_name,
                "clean_subgenres": clean_subs,
                "year": yr,
                "cached_disc_number": cached_dn,
                "cached_track_number": cached_tn,
                "language": str(r["language"] or ""),
                "plain_lyrics": str(r["plain_lyrics"] or ""),
                "track_summary": str(r["track_summary"] or ""),
                "track_macro_theme_id": r["track_macro_theme_id"],
                "bpm": float(sm.get("bpm") or 0.0),
                "camelot_code": str(r["camelot_code"] or ""),
                "tonal_mode": int(round(float(sm["tonal_mode"]))) if sm.get("tonal_mode") is not None else None,
                "rms_energy_mean": float(sm.get("rms_energy_mean") or 0.0),
            }
        )

    candidates: List[Dict[str, Any]] = []
    for key, bucket in grouped.items():
        tracks = bucket["tracks"]
        if len(tracks) < 2:
            continue

        for tr in tracks:
            cached_tn = tr.get("cached_track_number")
            cached_dn = tr.get("cached_disc_number")
            if isinstance(cached_tn, int) and 0 < cached_tn < 9999:
                tr["disc_num"] = int(cached_dn) if isinstance(cached_dn, int) and cached_dn > 0 else 1
                tr["track_num"] = int(cached_tn)
            else:
                dn, tn = _parse_disc_and_track_num_from_filename(tr.get("file_name", ""))
                tr["disc_num"] = dn
                tr["track_num"] = tn

        tracks.sort(
            key=lambda item: (
                1 if _ALBUM_TRACK_ALT_VARIANT_RE.search(item["title"]) else 0,
                1 if _ALBUM_TRACK_VARIANT_STRIP_RE.search(item["title"]) else 0,
                int(item["disc_num"]),
                int(item["track_num"]),
                int(item["id"]),
            )
        )

        deduped_tracks: List[Dict[str, Any]] = []
        seen_title_lyrics: set[Tuple[str, str]] = set()
        seen_base_titles: set[str] = set()
        for tr in tracks:
            base_title = _normalize_topic_name(_ALBUM_TRACK_VARIANT_STRIP_RE.sub("", tr["title"])) or _normalize_topic_name(tr["title"])
            lyrics_norm = re.sub(r"\s+", " ", _normalize_topic_name(tr["plain_lyrics"])).strip()
            lyrics_hash = hashlib.blake2b(lyrics_norm.encode("utf-8"), digest_size=16).hexdigest()
            if (base_title, lyrics_hash) in seen_title_lyrics:
                continue
            if base_title in seen_base_titles and _ALBUM_TRACK_ALT_VARIANT_RE.search(tr["title"]):
                continue
            seen_title_lyrics.add((base_title, lyrics_hash))
            seen_base_titles.add(base_title)
            deduped_tracks.append(tr)

        if len(deduped_tracks) < 2:
            continue

        deduped_tracks.sort(key=lambda item: (int(item["disc_num"]), int(item["track_num"]), int(item["id"])))

        sig = _compute_album_tracks_signature(deduped_tracks)
        prev = existing_sigs.get(key)
        if not force and prev and prev[1] == "analyzed":
            if prev[2] == sig:
                continue
            linked_ids = linked_by_album.get(prev[0])
            if linked_ids:
                matched = [t for t in tracks if int(t["id"]) in linked_ids]
                if (
                    len(matched) == len(linked_ids)
                    and len(matched) == len(deduped_tracks)
                    and _compute_album_tracks_signature(matched) == prev[2]
                ):
                    continue

        artist_name = max(bucket["artist_counts"].items(), key=lambda kv: kv[1])[0]
        album_name = max(bucket["album_counts"].items(), key=lambda kv: kv[1])[0]
        year_val = max(bucket["year_counts"].items(), key=lambda kv: kv[1])[0] if bucket["year_counts"] else None
        genre_val = max(bucket["genre_counts"].items(), key=lambda kv: kv[1])[0] if bucket["genre_counts"] else ""
        top_mg_id, top_mg_name = (
            max(bucket["macro_genre_counts"].items(), key=lambda kv: kv[1])[0]
            if bucket["macro_genre_counts"]
            else (0, "")
        )

        candidates.append(
            {
                "artist_norm": key[0],
                "album_norm": key[1],
                "artist_name": artist_name,
                "album_name": album_name,
                "year": year_val,
                "genre": genre_val,
                "macro_genre_id": top_mg_id,
                "macro_genre": top_mg_name,
                "clean_subgenres": list(bucket["clean_subgenres"][:4]),
                "tracks_signature": sig,
                "play_score": bucket["play_score"],
                "tracks": deduped_tracks,
            }
        )

    candidates.sort(key=lambda c: (-c["play_score"], -len(c["tracks"]), -(c["year"] or 0), c["artist_name"].lower()))
    return candidates[: max(1, int(limit))]


def _parse_story_acts_json(raw_json: Any) -> List[Dict[str, str]]:
    try:
        parsed = json.loads(raw_json or "[]")
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    acts: List[Dict[str, str]] = []
    for item in parsed[:8]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("act_title") or "").strip()
        summary = str(item.get("summary") or "").strip()
        track_range = str(item.get("track_range") or "").strip()
        if title or summary:
            acts.append(
                {
                    "act_title": title[:160],
                    "track_range": track_range[:80],
                    "summary": summary[:1200],
                }
            )
    return acts


def save_album_lyrics_llm_atomic(
    artist_norm: str,
    album_norm: str,
    artist_name: str,
    album_name: str,
    year: Optional[int],
    genre: str,
    llm_model: str,
    macro_theme_id: Optional[int],
    secondary_macro_theme_id: Optional[int],
    sub_topics: List[str],
    concept_summary: str,
    narrative_arc: str,
    emotional_progression: str,
    recurring_motifs: List[str],
    dominant_tone: str,
    album_valence: float,
    cohesion_score: float,
    tracks_signature: str,
    track_links: List[Dict[str, Any]],
    narrative_type: str = "thematic_cycle",
    full_story: str = "",
    story_acts: Optional[List[Dict[str, Any]]] = None,
    embedding: Optional[Union[List[float], np.ndarray]] = None,
    llm_status: str = "analyzed",
    error_message: str = "",
    db_path: Path = DB_PATH,
) -> int:
    """Persiste el perfil temático de un álbum y sus enlaces ordenados a las pistas."""
    now_iso = datetime.now(timezone.utc).isoformat()
    emb_blob: Optional[bytes] = None
    if embedding is not None:
        arr = np.asarray(embedding, dtype=np.float32).ravel()
        if arr.size > 0:
            emb_blob = arr.tobytes()

    sub_json = json.dumps([str(s).strip() for s in (sub_topics or []) if str(s).strip()][:6], ensure_ascii=False)
    motifs_json = json.dumps([str(m).strip() for m in (recurring_motifs or []) if str(m).strip()][:8], ensure_ascii=False)
    clean_acts: List[Dict[str, str]] = []
    for act in (story_acts or [])[:8]:
        if not isinstance(act, dict):
            continue
        a_title = str(act.get("act_title") or "").strip()[:160]
        a_range = str(act.get("track_range") or "").strip()[:80]
        a_sum = str(act.get("summary") or "").strip()[:1200]
        if a_title or a_sum:
            clean_acts.append({"act_title": a_title, "track_range": a_range, "summary": a_sum})
    acts_json = json.dumps(clean_acts, ensure_ascii=False)
    norm_ntype = str(narrative_type or "thematic_cycle").strip().lower()
    if norm_ntype not in ("story_concept", "thematic_cycle", "collection"):
        norm_ntype = "thematic_cycle"

    val_clamped = float(max(-1.0, min(1.0, album_valence)))
    coh_clamped = float(max(0.0, min(1.0, cohesion_score)))

    def _write() -> int:
        with get_db_connection(db_path) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT INTO lyric_albums (
                        artist_norm, album_norm, artist_name, album_name, year, genre,
                        llm_status, llm_model, macro_theme_id, secondary_macro_theme_id,
                        sub_topics_json, concept_summary, narrative_arc,
                        narrative_type, full_story, story_acts_json,
                        emotional_progression,
                        recurring_motifs_json, dominant_tone, album_valence, cohesion_score,
                        track_count, tracks_signature, album_embedding_blob, llm_analyzed_at, error_message
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(artist_norm, album_norm) DO UPDATE SET
                        artist_name = excluded.artist_name,
                        album_name = excluded.album_name,
                        year = excluded.year,
                        genre = excluded.genre,
                        llm_status = excluded.llm_status,
                        llm_model = excluded.llm_model,
                        macro_theme_id = excluded.macro_theme_id,
                        secondary_macro_theme_id = excluded.secondary_macro_theme_id,
                        sub_topics_json = excluded.sub_topics_json,
                        concept_summary = excluded.concept_summary,
                        narrative_arc = excluded.narrative_arc,
                        narrative_type = excluded.narrative_type,
                        full_story = excluded.full_story,
                        story_acts_json = excluded.story_acts_json,
                        emotional_progression = excluded.emotional_progression,
                        recurring_motifs_json = excluded.recurring_motifs_json,
                        dominant_tone = excluded.dominant_tone,
                        album_valence = excluded.album_valence,
                        cohesion_score = excluded.cohesion_score,
                        track_count = excluded.track_count,
                        tracks_signature = excluded.tracks_signature,
                        album_embedding_blob = excluded.album_embedding_blob,
                        llm_analyzed_at = excluded.llm_analyzed_at,
                        error_message = excluded.error_message;
                    """,
                    (
                        artist_norm,
                        album_norm,
                        artist_name,
                        album_name,
                        year,
                        genre or "",
                        llm_status,
                        llm_model,
                        macro_theme_id,
                        secondary_macro_theme_id,
                        sub_json,
                        (concept_summary or "").strip(),
                        (narrative_arc or "").strip(),
                        norm_ntype,
                        (full_story or "").strip(),
                        acts_json,
                        (emotional_progression or "").strip(),
                        motifs_json,
                        (dominant_tone or "").strip(),
                        val_clamped,
                        coh_clamped,
                        len(track_links),
                        tracks_signature,
                        emb_blob,
                        now_iso,
                        error_message,
                    ),
                )
                row = conn.execute(
                    "SELECT id FROM lyric_albums WHERE artist_norm = ? AND album_norm = ?;",
                    (artist_norm, album_norm),
                ).fetchone()
                local_album_id = int(row["id"])
                conn.execute("DELETE FROM album_lyric_tracks WHERE album_id = ?;", (local_album_id,))
                for idx, link in enumerate(track_links, start=1):
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO album_lyric_tracks (album_id, track_id, track_order, role_in_album)
                        VALUES (?, ?, ?, ?);
                        """,
                        (
                            local_album_id,
                            int(link["track_id"]),
                            int(link.get("track_order") or idx),
                            str(link.get("role_in_album") or "").strip()[:900],
                        ),
                    )
                conn.commit()
                return local_album_id
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    album_id = _run_db_write_with_retry(_write)
    invalidate_lyrics_summary_cache()
    return album_id


def _norm_sort_text(val: Any) -> str:
    """Normaliza texto en español (minúsculas y sin diacríticos) para ordenación SQLite."""
    if val is None:
        return ""
    s = str(val).strip().lower()
    if not s or s.isascii():
        return s
    return unicodedata.normalize("NFKD", s).translate(_COMBINING_MARKS_TABLE)


def _resolve_sort_spec(
    sort_by: Optional[str],
    sort_dir: Optional[str],
    default_dirs: Dict[str, str],
    fallback_key: str = "plays",
) -> Tuple[str, str]:
    """Resuelve y valida clave y dirección de ordenación mediante lista blanca."""
    key = (sort_by or fallback_key).strip().lower()
    if key not in default_dirs:
        key = fallback_key
    raw_dir = (sort_dir or "").strip().upper()
    direction = raw_dir if raw_dir in ("ASC", "DESC") else default_dirs[key]
    return key, direction


_ADDED_DATE_PARAM_RE = re.compile(r"^(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?")


def _parse_added_date_bounds(
    min_added_date: Optional[str],
    max_added_date: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """
    Convierte fechas opcionales ('YYYY', 'YYYY-MM' o 'YYYY-MM-DD') en límites ISO comparables:
    - lower_inclusive: 'YYYY-MM-DD' (para `col >= ?`)
    - upper_exclusive: 'YYYY-MM-DD' del día siguiente (para `col < ?`, aprovechando el índice B-tree).
    """
    lo_inc: Optional[str] = None
    hi_exc: Optional[str] = None
    if min_added_date and str(min_added_date).strip():
        m = _ADDED_DATE_PARAM_RE.match(str(min_added_date).strip())
        if m:
            y = int(m.group(1))
            mo = max(1, min(12, int(m.group(2)))) if m.group(2) else 1
            dy = max(1, min(31, int(m.group(3)))) if m.group(3) else 1
            try:
                lo_inc = datetime(y, mo, dy).strftime("%Y-%m-%d")
            except ValueError:
                lo_inc = f"{y:04d}-{mo:02d}-{dy:02d}"
    if max_added_date and str(max_added_date).strip():
        m = _ADDED_DATE_PARAM_RE.match(str(max_added_date).strip())
        if m:
            y = int(m.group(1))
            if m.group(2) is None:
                hi_exc = f"{y + 1:04d}-01-01"
            elif m.group(3) is None:
                mo = max(1, min(12, int(m.group(2))))
                if mo == 12:
                    hi_exc = f"{y + 1:04d}-01-01"
                else:
                    hi_exc = f"{y:04d}-{mo + 1:02d}-01"
            else:
                mo = max(1, min(12, int(m.group(2))))
                dy = max(1, min(31, int(m.group(3))))
                try:
                    hi_exc = (datetime(y, mo, dy) + timedelta(days=1)).strftime("%Y-%m-%d")
                except ValueError:
                    hi_exc = f"{y:04d}-{mo:02d}-{dy:02d}T99"
    return lo_inc, hi_exc


_ALBUM_SORT_DEFAULT_DIRS: Dict[str, str] = {
    "plays": "DESC",
    "rating": "DESC",
    "macro_theme": "ASC",
    "sub_topic": "ASC",
    "cohesion": "DESC",
    "valence": "DESC",
    "listen_coverage": "DESC",
    "last_played": "DESC",
    "file_added": "DESC",
    "track_count": "DESC",
    "year": "DESC",
    "artist": "ASC",
    "title": "ASC",
}


def fetch_lyric_albums(
    query: str = "",
    macro_theme_id: Optional[int] = None,
    macro_genre_id: Optional[int] = None,
    min_rating: Optional[float] = None,
    max_rating: Optional[float] = None,
    min_plays: Optional[int] = None,
    max_plays: Optional[int] = None,
    min_added_date: Optional[str] = None,
    max_added_date: Optional[str] = None,
    sort_by: str = "plays",
    sort_dir: Optional[str] = None,
    limit: int = 60,
    offset: int = 0,
    album_id: Optional[int] = None,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    """Lista los álbumes analizados con sus pistas enlazadas y roles narrativos."""
    q_clean = (query or "").strip()
    sort_key, direction = _resolve_sort_spec(sort_by, sort_dir, _ALBUM_SORT_DEFAULT_DIRS)
    alb_sub0_expr = (
        "CASE WHEN json_valid(la.sub_topics_json) "
        "THEN TRIM(COALESCE(json_extract(la.sub_topics_json, '$[0]'), '')) ELSE '' END"
    )
    alb_cov_expr = (
        "CASE WHEN COALESCE(agg.linked_track_count, 0) > 0 "
        "THEN (100.0 * COALESCE(agg.played_tracks_count, 0) / agg.linked_track_count) "
        "ELSE 0.0 END"
    )
    album_order_clauses = {
        "plays": (
            f"COALESCE(agg.total_scrobbles, 0) {direction}, "
            "COALESCE(agg.avg_rating, 0.0) DESC, COALESCE(la.track_count, 0) DESC, la.id DESC"
        ),
        "rating": (
            "CASE WHEN agg.avg_rating IS NULL OR agg.avg_rating <= 0.0 THEN 1 ELSE 0 END ASC, "
            f"COALESCE(agg.avg_rating, 0.0) {direction}, "
            "COALESCE(agg.rated_tracks_count, 0) DESC, COALESCE(agg.total_scrobbles, 0) DESC, la.id DESC"
        ),
        "macro_theme": (
            "CASE WHEN lmt1.name IS NULL OR TRIM(lmt1.name) = '' THEN 1 ELSE 0 END ASC, "
            f"es_norm(COALESCE(lmt1.name, '')) {direction}, "
            "CASE WHEN lmt2.name IS NULL OR TRIM(lmt2.name) = '' THEN 1 ELSE 0 END ASC, "
            "es_norm(COALESCE(lmt2.name, '')) ASC, "
            f"CASE WHEN ({alb_sub0_expr}) = '' THEN 1 ELSE 0 END ASC, "
            f"es_norm({alb_sub0_expr}) ASC, "
            "COALESCE(agg.total_scrobbles, 0) DESC, la.id DESC"
        ),
        "sub_topic": (
            f"CASE WHEN ({alb_sub0_expr}) = '' THEN 1 ELSE 0 END ASC, "
            f"es_norm({alb_sub0_expr}) {direction}, "
            "CASE WHEN lmt1.name IS NULL OR TRIM(lmt1.name) = '' THEN 1 ELSE 0 END ASC, "
            "es_norm(COALESCE(lmt1.name, '')) ASC, "
            "COALESCE(agg.total_scrobbles, 0) DESC, la.id DESC"
        ),
        "cohesion": (
            "CASE WHEN la.cohesion_score IS NULL THEN 1 ELSE 0 END ASC, "
            f"la.cohesion_score {direction}, COALESCE(agg.total_scrobbles, 0) DESC, la.id DESC"
        ),
        "valence": (
            "CASE WHEN la.album_valence IS NULL THEN 1 ELSE 0 END ASC, "
            f"la.album_valence {direction}, COALESCE(agg.total_scrobbles, 0) DESC, la.id DESC"
        ),
        "listen_coverage": (
            f"({alb_cov_expr}) {direction}, "
            "COALESCE(agg.total_scrobbles, 0) DESC, COALESCE(la.track_count, 0) DESC, la.id DESC"
        ),
        "last_played": (
            "CASE WHEN agg.last_played_at IS NULL OR TRIM(agg.last_played_at) = '' THEN 1 ELSE 0 END ASC, "
            f"agg.last_played_at {direction}, COALESCE(agg.total_scrobbles, 0) DESC, la.id DESC"
        ),
        "file_added": (
            "CASE WHEN agg.file_added_at IS NULL OR TRIM(agg.file_added_at) = '' THEN 1 ELSE 0 END ASC, "
            f"agg.file_added_at {direction}, COALESCE(agg.total_scrobbles, 0) DESC, la.id DESC"
        ),
        "track_count": f"COALESCE(la.track_count, 0) {direction}, COALESCE(la.year, 0) DESC, la.id DESC",
        "year": (
            "CASE WHEN COALESCE(la.year, 0) <= 0 THEN 1 ELSE 0 END ASC, "
            f"la.year {direction}, COALESCE(agg.total_scrobbles, 0) DESC, la.id DESC"
        ),
        "artist": (
            "CASE WHEN TRIM(COALESCE(la.artist_name, '')) = '' THEN 1 ELSE 0 END ASC, "
            f"es_norm(COALESCE(la.artist_name, '')) {direction}, "
            "COALESCE(la.year, 0) ASC, es_norm(COALESCE(la.album_name, '')) ASC, la.id ASC"
        ),
        "title": (
            "CASE WHEN TRIM(COALESCE(la.album_name, '')) = '' THEN 1 ELSE 0 END ASC, "
            f"es_norm(COALESCE(la.album_name, '')) {direction}, "
            "es_norm(COALESCE(la.artist_name, '')) ASC, la.id ASC"
        ),
    }
    order_sql = album_order_clauses[sort_key]

    with get_db_connection(db_path) as conn:
        if sort_key in ("macro_theme", "sub_topic", "artist", "title"):
            conn.create_function("es_norm", 1, _norm_sort_text)
        conds = ["la.llm_status = 'analyzed'"]
        params: List[Any] = []
        if album_id is not None:
            conds.append("la.id = ?")
            params.append(int(album_id))
        if q_clean:
            like_val = f"%{q_clean}%"
            conds.append(
                """(
                    la.album_name LIKE ? OR la.artist_name LIKE ? OR
                    la.concept_summary LIKE ? OR la.narrative_arc LIKE ? OR
                    COALESCE(la.full_story, '') LIKE ? OR
                    la.sub_topics_json LIKE ? OR la.recurring_motifs_json LIKE ? OR
                    COALESCE(agg.macro_genre, '') LIKE ? OR
                    COALESCE(agg.clean_subgenres_json, '') LIKE ?
                )"""
            )
            params.extend([like_val] * 9)
        if macro_theme_id is not None:
            conds.append("(la.macro_theme_id = ? OR la.secondary_macro_theme_id = ?)")
            params.extend([int(macro_theme_id), int(macro_theme_id)])
        if macro_genre_id is not None and int(macro_genre_id) > 0:
            conds.append("COALESCE(agg.macro_genre_id, 0) = ?")
            params.append(int(macro_genre_id))
        if min_rating is not None:
            conds.append("COALESCE(agg.avg_rating, 0.0) >= ?")
            params.append(float(min_rating))
        if max_rating is not None:
            conds.append("COALESCE(agg.avg_rating, 0.0) <= ?")
            params.append(float(max_rating))
        if min_plays is not None:
            conds.append("COALESCE(agg.total_scrobbles, 0) >= ?")
            params.append(int(min_plays))
        if max_plays is not None:
            conds.append("COALESCE(agg.total_scrobbles, 0) <= ?")
            params.append(int(max_plays))
        lo_add, hi_add = _parse_added_date_bounds(min_added_date, max_added_date)
        if lo_add is not None:
            conds.append("agg.file_added_at IS NOT NULL AND agg.file_added_at >= ?")
            params.append(lo_add)
        if hi_add is not None:
            conds.append("agg.file_added_at IS NOT NULL AND agg.file_added_at < ?")
            params.append(hi_add)

        agg_join_sql = """
                LEFT JOIN (
                    SELECT
                        alt.album_id,
                        COUNT(*) AS linked_track_count,
                        SUM(COALESCE(t.user_play_count, 0)) AS total_scrobbles,
                        SUM(CASE WHEN COALESCE(t.user_play_count, 0) > 0 THEN 1 ELSE 0 END) AS played_tracks_count,
                        AVG(CASE WHEN COALESCE(t.user_rating, 0.0) > 0.0 THEN t.user_rating END) AS avg_rating,
                        SUM(CASE WHEN COALESCE(t.user_rating, 0.0) > 0.0 THEN 1 ELSE 0 END) AS rated_tracks_count,
                        MAX(CASE WHEN t.last_played_at IS NOT NULL AND TRIM(t.last_played_at) != '' THEN t.last_played_at END) AS last_played_at,
                        MAX(CASE WHEN t.file_added_at IS NOT NULL AND TRIM(t.file_added_at) != '' THEN t.file_added_at END) AS file_added_at,
                        MAX(COALESCE(t.macro_genre_id, 0)) AS macro_genre_id,
                        MAX(CASE WHEN COALESCE(t.macro_genre_id, 0) > 0 THEN t.macro_genre ELSE '' END) AS macro_genre,
                        MAX(CASE WHEN COALESCE(t.macro_genre_id, 0) > 0 THEN t.clean_subgenres_json ELSE '[]' END) AS clean_subgenres_json
                    FROM album_lyric_tracks alt
                    JOIN tracks t ON t.id = alt.track_id
                    GROUP BY alt.album_id
                ) agg ON agg.album_id = la.id
        """

        where_sql = " AND ".join(conds)
        try:
            tot_row = conn.execute(
                f"SELECT COUNT(*) FROM lyric_albums la {agg_join_sql} WHERE {where_sql};",
                params,
            ).fetchone()
            total = int(tot_row[0] or 0) if tot_row else 0
            rows = conn.execute(
                f"""
                SELECT
                    la.*,
                    lmt1.name AS macro_theme_name,
                    lmt1.color_hex AS macro_theme_color,
                    lmt2.name AS secondary_macro_theme_name,
                    agg.avg_rating,
                    COALESCE(agg.rated_tracks_count, 0) AS rated_tracks_count,
                    agg.last_played_at,
                    agg.file_added_at,
                    COALESCE(agg.total_scrobbles, 0) AS agg_total_scrobbles,
                    COALESCE(agg.macro_genre_id, 0) AS macro_genre_id,
                    COALESCE(agg.macro_genre, '') AS macro_genre,
                    COALESCE(agg.clean_subgenres_json, '[]') AS clean_subgenres_json
                FROM lyric_albums la
                LEFT JOIN lyric_macro_themes lmt1 ON lmt1.id = la.macro_theme_id
                LEFT JOIN lyric_macro_themes lmt2 ON lmt2.id = la.secondary_macro_theme_id
                {agg_join_sql}
                WHERE {where_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?;
                """,
                params + [max(1, min(200, int(limit))), max(0, int(offset))],
            ).fetchall()
        except sqlite3.OperationalError:
            return {"total": 0, "items": []}

        album_ids = [int(r["id"]) for r in rows]
        tracks_by_album: Dict[int, List[Dict[str, Any]]] = {}
        if album_ids:
            ph = ",".join("?" for _ in album_ids)
            t_rows = conn.execute(
                f"""
                SELECT
                    alt.album_id,
                    alt.track_id,
                    alt.track_order,
                    alt.role_in_album,
                    t.title,
                    t.artist,
                    CASE WHEN json_valid(t.scalar_metrics_json)
                         THEN CAST(COALESCE(json_extract(t.scalar_metrics_json, '$.duration_sec'), 0) AS REAL)
                         ELSE 0.0 END AS duration_sec,
                    COALESCE(t.user_play_count, 0) AS user_play_count,
                    COALESCE(t.user_rating, 0.0) AS user_rating,
                    tl.macro_theme_id,
                    lmt.name AS macro_theme_name,
                    lmt.color_hex AS macro_theme_color,
                    COALESCE(tl.summary, '') AS track_summary,
                    COALESCE(tl.key_quote, '') AS key_quote,
                    COALESCE(tl.emotional_tone, '') AS emotional_tone,
                    COALESCE(tl.is_synced, 0) AS is_synced,
                    COALESCE(tl.source, '') AS lyrics_source,
                    COALESCE(tl.language, '') AS language
                FROM album_lyric_tracks alt
                JOIN tracks t ON t.id = alt.track_id
                LEFT JOIN track_lyrics tl ON tl.track_id = t.id
                LEFT JOIN lyric_macro_themes lmt ON lmt.id = tl.macro_theme_id
                WHERE alt.album_id IN ({ph})
                ORDER BY alt.album_id ASC, alt.track_order ASC, alt.track_id ASC;
                """,
                album_ids,
            ).fetchall()
            for tr in t_rows:
                tracks_by_album.setdefault(int(tr["album_id"]), []).append(
                    {
                        "track_id": int(tr["track_id"]),
                        "title": str(tr["title"] or ""),
                        "artist": str(tr["artist"] or ""),
                        "track_order": int(tr["track_order"] or 0),
                        "role_in_album": str(tr["role_in_album"] or ""),
                        "duration_sec": round(float(tr["duration_sec"] or 0.0), 1),
                        "user_play_count": int(tr["user_play_count"] or 0),
                        "user_rating": round(float(tr["user_rating"] or 0.0), 2),
                        "macro_theme_id": tr["macro_theme_id"],
                        "macro_theme_name": tr["macro_theme_name"],
                        "macro_theme_color": tr["macro_theme_color"],
                        "track_summary": str(tr["track_summary"] or ""),
                        "key_quote": str(tr["key_quote"] or ""),
                        "emotional_tone": str(tr["emotional_tone"] or ""),
                        "is_synced": bool(tr["is_synced"]),
                        "lyrics_source": str(tr["lyrics_source"] or ""),
                        "language": str(tr["language"] or ""),
                    }
                )

        items: List[Dict[str, Any]] = []
        for r in rows:
            aid = int(r["id"])
            row_keys = set(r.keys())
            try:
                subs = [str(s) for s in json.loads(r["sub_topics_json"] or "[]")]
            except Exception:
                subs = []
            try:
                motifs = [str(m) for m in json.loads(r["recurring_motifs_json"] or "[]")]
            except Exception:
                motifs = []
            story_acts = _parse_story_acts_json(r["story_acts_json"]) if "story_acts_json" in row_keys else []
            narrative_type = str(r["narrative_type"] or "thematic_cycle") if "narrative_type" in row_keys else "thematic_cycle"
            full_story = str(r["full_story"] or "") if "full_story" in row_keys else ""
            alb_tracks = tracks_by_album.get(aid, [])
            total_scrobbles = sum(int(t.get("user_play_count") or 0) for t in alb_tracks)
            played_tracks_count = sum(1 for t in alb_tracks if int(t.get("user_play_count") or 0) > 0)
            track_cnt = int(r["track_count"] or len(alb_tracks) or 0)
            denom = max(1, len(alb_tracks) or track_cnt)
            listen_coverage_pct = round(100.0 * played_tracks_count / denom, 1) if (alb_tracks or track_cnt) else 0.0
            items.append(
                {
                    "id": aid,
                    "artist_name": str(r["artist_name"] or ""),
                    "album_name": str(r["album_name"] or ""),
                    "year": r["year"],
                    "genre": str(r["genre"] or ""),
                    "macro_genre_id": int(r["macro_genre_id"] or 0),
                    "macro_genre": str(r["macro_genre"] or ""),
                    "clean_subgenres": _parse_clean_subgenres_json(r["clean_subgenres_json"]),
                    "llm_status": str(r["llm_status"] or "analyzed"),
                    "llm_model": str(r["llm_model"] or ""),
                    "macro_theme_id": r["macro_theme_id"],
                    "macro_theme_name": r["macro_theme_name"],
                    "macro_theme_color": r["macro_theme_color"],
                    "secondary_macro_theme_id": r["secondary_macro_theme_id"],
                    "secondary_macro_theme_name": r["secondary_macro_theme_name"],
                    "sub_topics": subs,
                    "concept_summary": str(r["concept_summary"] or ""),
                    "narrative_arc": str(r["narrative_arc"] or ""),
                    "narrative_type": narrative_type,
                    "full_story": full_story,
                    "story_acts": story_acts,
                    "emotional_progression": str(r["emotional_progression"] or ""),
                    "recurring_motifs": motifs,
                    "dominant_tone": str(r["dominant_tone"] or ""),
                    "album_valence": float(r["album_valence"]) if r["album_valence"] is not None else None,
                    "cohesion_score": float(r["cohesion_score"]) if r["cohesion_score"] is not None else None,
                    "track_count": int(r["track_count"] or 0),
                    "total_scrobbles": total_scrobbles,
                    "played_tracks_count": played_tracks_count,
                    "listen_coverage_pct": listen_coverage_pct,
                    "avg_rating": round(float(r["avg_rating"]), 2) if r["avg_rating"] is not None else None,
                    "rated_tracks_count": int(r["rated_tracks_count"] or 0),
                    "last_played_at": r["last_played_at"],
                    "file_added_at": r["file_added_at"],
                    "llm_analyzed_at": r["llm_analyzed_at"],
                    "tracks": alb_tracks,
                }
            )
        return {"total": total, "items": items}


def get_lyric_album_by_id(album_id: int, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    """Obtiene el perfil temático y narrativo completo de un álbum por su ID."""
    res = fetch_lyric_albums(album_id=int(album_id), limit=1, offset=0, db_path=db_path)
    items = res.get("items") or []
    return items[0] if items else None


def fetch_all_analyzed_album_profiles_for_rag(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Carga perfiles temáticos de álbumes y roles por pista para enriquecer el Chatbot RAG."""
    with get_db_connection(db_path) as conn:
        try:
            rows = conn.execute(
                """
                SELECT
                    la.*,
                    lmt1.name AS macro_theme_name,
                    lmt2.name AS secondary_macro_theme_name
                FROM lyric_albums la
                LEFT JOIN lyric_macro_themes lmt1 ON lmt1.id = la.macro_theme_id
                LEFT JOIN lyric_macro_themes lmt2 ON lmt2.id = la.secondary_macro_theme_id
                WHERE la.llm_status = 'analyzed';
                """
            ).fetchall()
        except sqlite3.OperationalError:
            return []

        roles_by_album: Dict[int, List[Dict[str, Any]]] = {}
        role_rows = conn.execute(
            """
            SELECT alt.album_id, alt.track_id, alt.track_order, alt.role_in_album, t.title,
                   COALESCE(t.user_play_count, 0) AS user_play_count,
                   COALESCE(t.user_rating, 0.0) AS user_rating
            FROM album_lyric_tracks alt
            JOIN tracks t ON t.id = alt.track_id
            ORDER BY alt.album_id ASC, alt.track_order ASC, alt.track_id ASC;
            """
        ).fetchall()
        for rr in role_rows:
            roles_by_album.setdefault(int(rr["album_id"]), []).append(
                {
                    "track_id": int(rr["track_id"]),
                    "track_order": int(rr["track_order"] or 0),
                    "title": str(rr["title"] or ""),
                    "role_in_album": str(rr["role_in_album"] or ""),
                    "user_play_count": int(rr["user_play_count"] or 0),
                    "user_rating": round(float(rr["user_rating"] or 0.0), 2),
                }
            )

        out: List[Dict[str, Any]] = []
        for r in rows:
            aid = int(r["id"])
            try:
                subs = [str(s) for s in json.loads(r["sub_topics_json"] or "[]")]
            except Exception:
                subs = []
            try:
                motifs = [str(m) for m in json.loads(r["recurring_motifs_json"] or "[]")]
            except Exception:
                motifs = []
            blob = r["album_embedding_blob"]
            row_keys = set(r.keys())
            t_roles = roles_by_album.get(aid, [])
            total_scrobbles = sum(int(tr.get("user_play_count") or 0) for tr in t_roles)
            played_tracks_count = sum(1 for tr in t_roles if int(tr.get("user_play_count") or 0) > 0)
            track_cnt = int(r["track_count"] or len(t_roles) or 0)
            denom = max(1, len(t_roles) or track_cnt)
            listen_coverage_pct = round(100.0 * played_tracks_count / denom, 1) if (t_roles or track_cnt) else 0.0
            out.append(
                {
                    "id": aid,
                    "artist_norm": str(r["artist_norm"] or ""),
                    "album_norm": str(r["album_norm"] or ""),
                    "artist_name": str(r["artist_name"] or ""),
                    "album_name": str(r["album_name"] or ""),
                    "year": r["year"],
                    "genre": str(r["genre"] or ""),
                    "macro_theme_id": r["macro_theme_id"],
                    "macro_theme_name": r["macro_theme_name"],
                    "secondary_macro_theme_id": r["secondary_macro_theme_id"],
                    "secondary_macro_theme_name": r["secondary_macro_theme_name"],
                    "sub_topics": subs,
                    "concept_summary": str(r["concept_summary"] or ""),
                    "narrative_arc": str(r["narrative_arc"] or ""),
                    "narrative_type": str(r["narrative_type"] or "thematic_cycle") if "narrative_type" in row_keys else "thematic_cycle",
                    "full_story": str(r["full_story"] or "") if "full_story" in row_keys else "",
                    "story_acts": _parse_story_acts_json(r["story_acts_json"]) if "story_acts_json" in row_keys else [],
                    "emotional_progression": str(r["emotional_progression"] or ""),
                    "recurring_motifs": motifs,
                    "dominant_tone": str(r["dominant_tone"] or ""),
                    "album_valence": float(r["album_valence"]) if r["album_valence"] is not None else None,
                    "cohesion_score": float(r["cohesion_score"]) if r["cohesion_score"] is not None else None,
                    "track_count": int(r["track_count"] or 0),
                    "total_scrobbles": total_scrobbles,
                    "played_tracks_count": played_tracks_count,
                    "listen_coverage_pct": listen_coverage_pct,
                    "track_roles": t_roles,
                    "embedding": np.frombuffer(blob, dtype=np.float32).copy() if blob else None,
                }
            )
        return out


def fetch_lyrics_macro_themes_stats(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Devuelve los macro-temas canónicos con métricas agregadas, top sub-temas y alma musical."""
    sig = (
        str(db_path),
        len(CANONICAL_LYRIC_MACRO_THEMES),
        get_completed_library_signature(db_path),
        get_lyrics_overlay_signature(db_path),
    )
    if _lyrics_summary_cache["macro_sig"] == sig and _lyrics_summary_cache["macro_themes"] is not None:
        return [dict(item) for item in _lyrics_summary_cache["macro_themes"]]

    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                lmt.id,
                lmt.slug,
                lmt.name,
                lmt.description,
                lmt.color_hex,
                COALESCE(agg.track_count, 0) AS track_count,
                agg.avg_valence,
                agg.avg_poetic_density
            FROM lyric_macro_themes lmt
            LEFT JOIN (
                SELECT
                    tl.macro_theme_id,
                    COUNT(tl.track_id) AS track_count,
                    AVG(tl.lyric_valence) AS avg_valence,
                    AVG(tl.poetic_density) AS avg_poetic_density
                FROM track_lyrics tl INDEXED BY idx_track_lyrics_cover
                JOIN tracks t INDEXED BY idx_tracks_lyrics_cover ON t.id = tl.track_id
                WHERE tl.llm_status = 'analyzed'
                  AND tl.macro_theme_id IS NOT NULL
                  AND t.status = 'COMPLETED'
                GROUP BY tl.macro_theme_id
            ) agg ON agg.macro_theme_id = lmt.id
            ORDER BY lmt.id ASC;
            """
        ).fetchall()

        topics_by_macro: Dict[int, List[str]] = {}
        topic_items_by_macro: Dict[int, List[Dict[str, Any]]] = {}
        t_rows = conn.execute(
            """
            SELECT id, macro_theme_id, name, track_count
            FROM (
                SELECT
                    id,
                    macro_theme_id,
                    name,
                    track_count,
                    ROW_NUMBER() OVER (
                        PARTITION BY macro_theme_id
                        ORDER BY track_count DESC, id ASC
                    ) AS rn
                FROM lyric_topics
                WHERE macro_theme_id IS NOT NULL AND track_count > 0
            )
            WHERE rn <= 6
            ORDER BY macro_theme_id ASC, rn ASC;
            """
        ).fetchall()
        for tr in t_rows:
            mid = int(tr["macro_theme_id"])
            t_name = str(tr["name"])
            topics_by_macro.setdefault(mid, []).append(t_name)
            topic_items_by_macro.setdefault(mid, []).append(
                {
                    "id": int(tr["id"]),
                    "name": t_name,
                    "track_count": int(tr["track_count"] or 0),
                }
            )

        # Top 4 artistas insignia reales por macro-tema (100% cubierto por índices)
        artists_by_macro: Dict[int, List[str]] = {}
        a_rows = conn.execute(
            """
            SELECT macro_theme_id, artist_name
            FROM (
                SELECT
                    macro_theme_id,
                    artist_name,
                    ROW_NUMBER() OVER (
                        PARTITION BY macro_theme_id
                        ORDER BY (track_cnt * 2 + total_plays) DESC, track_cnt DESC, artist_name ASC
                    ) AS rn
                FROM (
                    SELECT
                        tl.macro_theme_id AS macro_theme_id,
                        MIN(TRIM(t.artist)) AS artist_name,
                        COUNT(*) AS track_cnt,
                        SUM(COALESCE(t.user_play_count, 0)) AS total_plays
                    FROM track_lyrics tl INDEXED BY idx_track_lyrics_cover
                    JOIN tracks t INDEXED BY idx_tracks_lyrics_cover ON t.id = tl.track_id
                    WHERE tl.llm_status = 'analyzed'
                      AND tl.macro_theme_id IS NOT NULL
                      AND t.status = 'COMPLETED'
                      AND TRIM(COALESCE(t.artist, '')) != ''
                    GROUP BY tl.macro_theme_id, LOWER(TRIM(t.artist))
                )
            )
            WHERE rn <= 4
            ORDER BY macro_theme_id ASC, rn ASC;
            """
        ).fetchall()
        for ar in a_rows:
            mid = int(ar["macro_theme_id"])
            a_name = str(ar["artist_name"] or "").strip()
            if a_name:
                artists_by_macro.setdefault(mid, []).append(a_name)

        # Top 20 pistas representativas por macro-tema para portadas deduplicadas y pool de citas
        sample_rows = conn.execute(
            """
            SELECT macro_theme_id, track_id, artist, album, title
            FROM (
                SELECT
                    tl.macro_theme_id AS macro_theme_id,
                    t.id AS track_id,
                    COALESCE(t.artist, '') AS artist,
                    COALESCE(t.album, '') AS album,
                    COALESCE(t.title, '') AS title,
                    ROW_NUMBER() OVER (
                        PARTITION BY tl.macro_theme_id
                        ORDER BY COALESCE(t.user_play_count, 0) DESC, COALESCE(t.user_rating, 0.0) DESC, t.id ASC
                    ) AS rn
                FROM track_lyrics tl INDEXED BY idx_track_lyrics_cover
                JOIN tracks t INDEXED BY idx_tracks_lyrics_cover ON t.id = tl.track_id
                WHERE tl.llm_status = 'analyzed'
                  AND tl.macro_theme_id IS NOT NULL
                  AND t.status = 'COMPLETED'
            )
            WHERE rn <= 20
            ORDER BY macro_theme_id ASC, rn ASC;
            """
        ).fetchall()

        samples_by_macro: Dict[int, List[sqlite3.Row]] = {}
        all_sample_tids: List[int] = []
        for sr in sample_rows:
            mid = int(sr["macro_theme_id"])
            samples_by_macro.setdefault(mid, []).append(sr)
            all_sample_tids.append(int(sr["track_id"]))

        quotes_by_tid: Dict[int, str] = {}
        if all_sample_tids:
            ph = ",".join("?" for _ in all_sample_tids)
            q_rows = conn.execute(
                f"SELECT track_id, COALESCE(key_quote, '') AS key_quote FROM track_lyrics WHERE track_id IN ({ph});",
                all_sample_tids,
            ).fetchall()
            for qr in q_rows:
                q_txt = str(qr["key_quote"] or "").strip()
                if q_txt:
                    quotes_by_tid[int(qr["track_id"])] = q_txt

        artworks_by_macro: Dict[int, List[int]] = {}
        quote_by_macro: Dict[int, Optional[Dict[str, str]]] = {}
        quotes_by_macro: Dict[int, List[Dict[str, str]]] = {}
        for mid, s_list in samples_by_macro.items():
            chosen_ids: List[int] = []
            seen_album_keys = set()
            seen_artists = set()

            # Paso 1: priorizar álbumes y artistas distintos para un mini-collage variado
            for sr in s_list:
                if len(chosen_ids) >= 3:
                    break
                tid = int(sr["track_id"])
                art_norm = str(sr["artist"] or "").strip().lower()
                alb_norm = str(sr["album"] or "").strip().lower()
                alb_key = f"{art_norm}::{alb_norm}" if alb_norm else f"{art_norm}::{tid}"
                if alb_key not in seen_album_keys and (not art_norm or art_norm not in seen_artists):
                    seen_album_keys.add(alb_key)
                    if art_norm:
                        seen_artists.add(art_norm)
                    chosen_ids.append(tid)

            # Paso 2: completar hasta 3 con álbumes distintos aunque repitan artista
            if len(chosen_ids) < 3:
                for sr in s_list:
                    if len(chosen_ids) >= 3:
                        break
                    tid = int(sr["track_id"])
                    if tid in chosen_ids:
                        continue
                    art_norm = str(sr["artist"] or "").strip().lower()
                    alb_norm = str(sr["album"] or "").strip().lower()
                    alb_key = f"{art_norm}::{alb_norm}" if alb_norm else f"{art_norm}::{tid}"
                    if alb_key not in seen_album_keys or not chosen_ids:
                        seen_album_keys.add(alb_key)
                        chosen_ids.append(tid)

            # Paso 3: completar hasta 3 con pistas restantes si aún faltan
            if len(chosen_ids) < 3:
                for sr in s_list:
                    if len(chosen_ids) >= 3:
                        break
                    tid = int(sr["track_id"])
                    if tid not in chosen_ids:
                        chosen_ids.append(tid)

            artworks_by_macro[mid] = chosen_ids

            macro_quotes: List[Dict[str, str]] = []
            seen_quote_texts = set()
            for sr in s_list:
                tid = int(sr["track_id"])
                q_txt = quotes_by_tid.get(tid)
                if not q_txt:
                    continue
                q_norm = q_txt.lower()
                if q_norm in seen_quote_texts:
                    continue
                seen_quote_texts.add(q_norm)
                macro_quotes.append(
                    {
                        "text": q_txt,
                        "artist": str(sr["artist"] or "").strip(),
                        "title": str(sr["title"] or "").strip(),
                    }
                )
                if len(macro_quotes) >= 10:
                    break
            quotes_by_macro[mid] = macro_quotes
            quote_by_macro[mid] = macro_quotes[0] if macro_quotes else None

        result = [
            {
                "id": int(r["id"]),
                "slug": str(r["slug"]),
                "name": str(r["name"]),
                "description": str(r["description"]),
                "color_hex": str(r["color_hex"]),
                "track_count": int(r["track_count"] or 0),
                "avg_valence": round(float(r["avg_valence"]), 3) if r["avg_valence"] is not None else 0.0,
                "avg_poetic_density": round(float(r["avg_poetic_density"]), 3) if r["avg_poetic_density"] is not None else 0.0,
                "top_topics": topics_by_macro.get(int(r["id"]), []),
                "top_topic_items": topic_items_by_macro.get(int(r["id"]), []),
                "top_artists": artists_by_macro.get(int(r["id"]), []),
                "artwork_track_ids": artworks_by_macro.get(int(r["id"]), []),
                "sample_quote": quote_by_macro.get(int(r["id"])),
                "sample_quotes": quotes_by_macro.get(int(r["id"]), []),
            }
            for r in rows
        ]
    _lyrics_summary_cache["macro_sig"] = sig
    _lyrics_summary_cache["macro_themes"] = result
    return [dict(item) for item in result]


def fetch_lyric_topics(
    macro_theme_id: Optional[int] = None,
    limit: int = 120,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Lista los sub-temas agrupados ordenados por frecuencia."""
    sig = (str(db_path), get_lyrics_overlay_signature(db_path))
    cache_key = (sig, macro_theme_id, max(1, int(limit)))
    topics_cache: Dict[Any, List[Dict[str, Any]]] = _lyrics_summary_cache["topics_cache"]
    if cache_key in topics_cache:
        return [dict(item) for item in topics_cache[cache_key]]

    with get_db_connection(db_path) as conn:
        conds = ["lt.track_count > 0"]
        params: List[Any] = []
        if macro_theme_id is not None:
            conds.append("lt.macro_theme_id = ?")
            params.append(int(macro_theme_id))
        where_sql = " AND ".join(conds)
        sql = f"""
            SELECT
                lt.id,
                lt.name,
                lt.normalized_name,
                lt.macro_theme_id,
                lmt.name AS macro_theme_name,
                lmt.color_hex AS macro_theme_color,
                lt.description,
                lt.keywords_json,
                lt.track_count
            FROM lyric_topics lt
            LEFT JOIN lyric_macro_themes lmt ON lmt.id = lt.macro_theme_id
            WHERE {where_sql}
            ORDER BY lt.track_count DESC, lt.id ASC
            LIMIT ?;
        """
        params.append(max(1, int(limit)))
        rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            try:
                kw = json.loads(r["keywords_json"] or "[]")
            except Exception:
                kw = []
            out.append(
                {
                    "id": int(r["id"]),
                    "name": str(r["name"]),
                    "macro_theme_id": r["macro_theme_id"],
                    "macro_theme_name": r["macro_theme_name"],
                    "macro_theme_color": r["macro_theme_color"],
                    "description": str(r["description"] or ""),
                    "keywords": [str(k) for k in kw],
                    "track_count": int(r["track_count"] or 0),
                }
            )
    if len(topics_cache) > 32:
        topics_cache.clear()
    topics_cache[cache_key] = out
    return [dict(item) for item in out]


def fetch_topic_scope_info(
    topic_id: int,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    """Devuelve metadatos del sub-tema (`name`, `macro_theme_id`) y el conjunto de `track_id` asociados."""
    tid = int(topic_id)
    with get_db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, name, macro_theme_id FROM lyric_topics WHERE id = ?;",
            (tid,),
        ).fetchone()
        rows = conn.execute(
            "SELECT track_id FROM track_lyric_topics WHERE topic_id = ?;",
            (tid,),
        ).fetchall()
    return {
        "id": tid,
        "name": str(row["name"]) if row and row["name"] is not None else "",
        "macro_theme_id": (
            int(row["macro_theme_id"])
            if (row and row["macro_theme_id"] is not None)
            else None
        ),
        "track_ids": {int(r[0]) for r in rows},
    }


_TRACK_SORT_DEFAULT_DIRS: Dict[str, str] = {
    "plays": "DESC",
    "rating": "DESC",
    "macro_theme": "ASC",
    "sub_topic": "ASC",
    "last_played": "DESC",
    "file_added": "DESC",
    "valence": "DESC",
    "poetic_density": "DESC",
    "bpm": "DESC",
    "year": "DESC",
    "duration": "DESC",
    "artist": "ASC",
    "title": "ASC",
}


def search_lyrics_database_tracks(
    query: str = "",
    macro_theme_id: Optional[int] = None,
    topic_id: Optional[int] = None,
    macro_genre_id: Optional[int] = None,
    language: Optional[str] = None,
    status: Optional[str] = None,
    min_valence: Optional[float] = None,
    max_valence: Optional[float] = None,
    min_rating: Optional[float] = None,
    max_rating: Optional[float] = None,
    min_plays: Optional[int] = None,
    max_plays: Optional[int] = None,
    min_added_date: Optional[str] = None,
    max_added_date: Optional[str] = None,
    sort_by: str = "plays",
    sort_dir: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    """Busca y filtra pistas en la base de datos de letras, temas y resúmenes."""
    q_clean = (query or "").strip()
    sort_key, direction = _resolve_sort_spec(sort_by, sort_dir, _TRACK_SORT_DEFAULT_DIRS)
    sub0_expr = (
        "CASE WHEN json_valid(tl.sub_topics_json) "
        "THEN TRIM(COALESCE(json_extract(tl.sub_topics_json, '$[0]'), '')) ELSE '' END"
    )
    sub1_expr = (
        "CASE WHEN json_valid(tl.sub_topics_json) "
        "THEN TRIM(COALESCE(json_extract(tl.sub_topics_json, '$[1]'), '')) ELSE '' END"
    )
    bpm_expr = (
        "CASE WHEN json_valid(t.scalar_metrics_json) "
        "THEN CAST(COALESCE(json_extract(t.scalar_metrics_json, '$.bpm'), 0) AS REAL) ELSE 0.0 END"
    )
    dur_expr = (
        "CASE WHEN json_valid(t.scalar_metrics_json) "
        "THEN CAST(COALESCE(json_extract(t.scalar_metrics_json, '$.duration_sec'), 0) AS REAL) ELSE 0.0 END"
    )
    status_rank_expr = (
        "CASE WHEN tl.llm_status = 'analyzed' THEN 0 "
        "WHEN tl.lyrics_status IN ('found','synced') THEN 1 ELSE 2 END"
    )
    track_order_clauses = {
        "plays": (
            f"COALESCE(t.user_play_count, 0) {direction}, "
            f"{status_rank_expr} ASC, COALESCE(t.user_rating, 0.0) DESC, t.id DESC"
        ),
        "rating": (
            "CASE WHEN COALESCE(t.user_rating, 0.0) <= 0.0 THEN 1 ELSE 0 END ASC, "
            f"COALESCE(t.user_rating, 0.0) {direction}, COALESCE(t.user_play_count, 0) DESC, t.id DESC"
        ),
        "macro_theme": (
            "CASE WHEN lmt.name IS NULL OR TRIM(lmt.name) = '' THEN 1 ELSE 0 END ASC, "
            f"es_norm(COALESCE(lmt.name, '')) {direction}, "
            f"CASE WHEN ({sub0_expr}) = '' THEN 1 ELSE 0 END ASC, "
            f"es_norm({sub0_expr}) ASC, COALESCE(t.user_play_count, 0) DESC, t.id DESC"
        ),
        "sub_topic": (
            f"CASE WHEN ({sub0_expr}) = '' THEN 1 ELSE 0 END ASC, "
            f"es_norm({sub0_expr}) {direction}, "
            f"CASE WHEN ({sub1_expr}) = '' THEN 1 ELSE 0 END ASC, "
            f"es_norm({sub1_expr}) ASC, "
            "CASE WHEN lmt.name IS NULL OR TRIM(lmt.name) = '' THEN 1 ELSE 0 END ASC, "
            "es_norm(COALESCE(lmt.name, '')) ASC, COALESCE(t.user_play_count, 0) DESC, t.id DESC"
        ),
        "last_played": (
            "CASE WHEN t.last_played_at IS NULL OR TRIM(t.last_played_at) = '' THEN 1 ELSE 0 END ASC, "
            f"t.last_played_at {direction}, COALESCE(t.user_play_count, 0) DESC, t.id DESC"
        ),
        "file_added": (
            "CASE WHEN t.file_added_at IS NULL OR TRIM(t.file_added_at) = '' THEN 1 ELSE 0 END ASC, "
            f"t.file_added_at {direction}, COALESCE(t.user_play_count, 0) DESC, t.id DESC"
        ),
        "valence": (
            "CASE WHEN tl.lyric_valence IS NULL THEN 1 ELSE 0 END ASC, "
            f"tl.lyric_valence {direction}, COALESCE(t.user_play_count, 0) DESC, t.id DESC"
        ),
        "poetic_density": (
            "CASE WHEN tl.poetic_density IS NULL THEN 1 ELSE 0 END ASC, "
            f"tl.poetic_density {direction}, COALESCE(t.user_play_count, 0) DESC, t.id DESC"
        ),
        "bpm": (
            f"CASE WHEN ({bpm_expr}) <= 0.0 THEN 1 ELSE 0 END ASC, "
            f"({bpm_expr}) {direction}, COALESCE(t.user_play_count, 0) DESC, t.id DESC"
        ),
        "year": (
            "CASE WHEN COALESCE(t.year, 0) <= 0 THEN 1 ELSE 0 END ASC, "
            f"t.year {direction}, COALESCE(t.user_play_count, 0) DESC, t.id DESC"
        ),
        "duration": (
            f"CASE WHEN ({dur_expr}) <= 0.0 THEN 1 ELSE 0 END ASC, "
            f"({dur_expr}) {direction}, COALESCE(t.user_play_count, 0) DESC, t.id DESC"
        ),
        "artist": (
            "CASE WHEN TRIM(COALESCE(t.artist, '')) = '' THEN 1 ELSE 0 END ASC, "
            f"es_norm(COALESCE(t.artist, '')) {direction}, "
            "es_norm(COALESCE(t.album, '')) ASC, es_norm(COALESCE(t.title, '')) ASC, t.id ASC"
        ),
        "title": (
            "CASE WHEN TRIM(COALESCE(t.title, '')) = '' THEN 1 ELSE 0 END ASC, "
            f"es_norm(COALESCE(t.title, '')) {direction}, "
            "es_norm(COALESCE(t.artist, '')) ASC, t.id ASC"
        ),
    }
    order_sql = track_order_clauses[sort_key]

    st_lower = (status or "").strip().lower()
    allows_unindexed_lyrics = (
        st_lower not in ("analyzed", "found", "synced")
        and macro_theme_id is None
        and topic_id is None
        and not language
        and min_valence is None
        and max_valence is None
    )

    with get_db_connection(db_path) as conn:
        if sort_key in ("macro_theme", "sub_topic", "artist", "title") or (
            bool(q_clean) and allows_unindexed_lyrics
        ):
            conn.create_function("es_norm", 1, _norm_sort_text)
        conds = ["t.status = 'COMPLETED'"]
        params: List[Any] = []
        fts_used = False
        fts_param_count = 0

        if q_clean:
            fts_q = _sanitize_fts5_query(q_clean)
            if _FTS5_AVAILABLE and fts_q:
                fts_used = True
                if allows_unindexed_lyrics:
                    raw_tokens = [
                        tok
                        for tok in re.findall(r"[^\W_]+", q_clean)
                        if len(tok) >= 2 or not tok.isascii()
                    ][:12]
                    meta_parts = []
                    meta_params: List[str] = []
                    for tok in raw_tokens:
                        norm_tok = _norm_sort_text(tok)
                        if not norm_tok:
                            continue
                        like_tok = f"%{norm_tok}%"
                        meta_parts.append(
                            "(es_norm(t.title) LIKE ? OR es_norm(t.artist) LIKE ? OR es_norm(t.album) LIKE ?)"
                        )
                        meta_params.extend([like_tok, like_tok, like_tok])
                    if meta_parts:
                        conds.append(
                            f"(t.id IN (SELECT track_id FROM track_lyrics_fts WHERE track_lyrics_fts MATCH ?) OR ({' AND '.join(meta_parts)}))"
                        )
                        params.append(fts_q)
                        params.extend(meta_params)
                        fts_param_count = 1 + len(meta_params)
                    else:
                        conds.append(
                            "t.id IN (SELECT track_id FROM track_lyrics_fts WHERE track_lyrics_fts MATCH ?)"
                        )
                        params.append(fts_q)
                        fts_param_count = 1
                else:
                    conds.append(
                        "t.id IN (SELECT track_id FROM track_lyrics_fts WHERE track_lyrics_fts MATCH ?)"
                    )
                    params.append(fts_q)
                    fts_param_count = 1
            else:
                like_val = f"%{q_clean}%"
                conds.append(
                    """(
                        t.title LIKE ? OR t.artist LIKE ? OR t.album LIKE ? OR
                        tl.plain_lyrics LIKE ? OR tl.summary LIKE ? OR
                        tl.sub_topics_json LIKE ? OR tl.key_quote LIKE ?
                    )"""
                )
                params.extend([like_val] * 7)

        if macro_theme_id is not None:
            conds.append("tl.macro_theme_id = ?")
            params.append(int(macro_theme_id))

        if topic_id is not None:
            conds.append(
                "EXISTS (SELECT 1 FROM track_lyric_topics tlt WHERE tlt.track_id = t.id AND tlt.topic_id = ?)"
            )
            params.append(int(topic_id))

        if macro_genre_id is not None and int(macro_genre_id) > 0:
            conds.append("COALESCE(t.macro_genre_id, 0) = ?")
            params.append(int(macro_genre_id))

        if language:
            conds.append("LOWER(COALESCE(tl.language, '')) = LOWER(?)")
            params.append(language.strip())

        if status:
            st = status.strip().lower()
            if st == "analyzed":
                conds.append("tl.llm_status = 'analyzed'")
            elif st == "found":
                conds.append("tl.lyrics_status IN ('found', 'synced')")
            elif st == "synced":
                conds.append("(tl.lyrics_status = 'synced' OR tl.is_synced = 1)")
            elif st == "not_found":
                conds.append("tl.lyrics_status = 'not_found'")
            elif st == "instrumental":
                conds.append("(tl.lyrics_status = 'instrumental' OR COALESCE(t.is_instrumental, 0) = 1)")
            elif st == "pending":
                conds.append("COALESCE(tl.lyrics_status, 'pending') = 'pending' AND COALESCE(t.is_instrumental, 0) = 0")

        if min_valence is not None:
            conds.append("tl.lyric_valence >= ?")
            params.append(float(min_valence))
        if max_valence is not None:
            conds.append("tl.lyric_valence <= ?")
            params.append(float(max_valence))
        if min_rating is not None:
            conds.append("COALESCE(t.user_rating, 0.0) >= ?")
            params.append(float(min_rating))
        if max_rating is not None:
            conds.append("COALESCE(t.user_rating, 0.0) <= ?")
            params.append(float(max_rating))
        if min_plays is not None:
            conds.append("COALESCE(t.user_play_count, 0) >= ?")
            params.append(int(min_plays))
        if max_plays is not None:
            conds.append("COALESCE(t.user_play_count, 0) <= ?")
            params.append(int(max_plays))
        lo_add, hi_add = _parse_added_date_bounds(min_added_date, max_added_date)
        if lo_add is not None:
            conds.append("t.file_added_at IS NOT NULL AND t.file_added_at >= ?")
            params.append(lo_add)
        if hi_add is not None:
            conds.append("t.file_added_at IS NOT NULL AND t.file_added_at < ?")
            params.append(hi_add)

        where_sql = " AND ".join(conds)
        # Cuando el filtro exige fila existente en track_lyrics, INNER JOIN permite usar los índices de tl
        requires_tl = (
            macro_theme_id is not None
            or topic_id is not None
            or bool(language)
            or min_valence is not None
            or max_valence is not None
            or st_lower in ("analyzed", "found", "synced", "not_found")
        )
        tl_join = "INNER JOIN" if requires_tl else "LEFT JOIN"

        t_index_clause = "" if (macro_genre_id is not None and int(macro_genre_id) > 0) else "INDEXED BY idx_tracks_lyrics_cover"

        def _run_query(w_sql: str, w_params: List[Any]) -> Tuple[int, List[sqlite3.Row]]:
            tot_row = conn.execute(
                f"""
                SELECT COUNT(*)
                FROM tracks t {t_index_clause}
                {tl_join} track_lyrics tl INDEXED BY idx_track_lyrics_cover ON tl.track_id = t.id
                WHERE {w_sql};
                """,
                w_params,
            ).fetchone()
            total_n = int(tot_row[0] or 0) if tot_row else 0
            if total_n == 0:
                return 0, []

            # Fase 1 (Deferred Join): seleccionar solo t.id usando índices cubrientes antes de leer overflow pages
            page_id_rows = conn.execute(
                f"""
                SELECT t.id
                FROM tracks t {t_index_clause}
                {tl_join} track_lyrics tl INDEXED BY idx_track_lyrics_cover ON tl.track_id = t.id
                LEFT JOIN lyric_macro_themes lmt ON lmt.id = tl.macro_theme_id
                WHERE {w_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?;
                """,
                w_params + [max(1, min(200, int(limit))), max(0, int(offset))],
            ).fetchall()
            page_ids = [int(r[0]) for r in page_id_rows]
            if not page_ids:
                return total_n, []

            # Fase 2: recuperar las columnas completas únicamente para los ≤limit IDs de la página
            placeholders = ",".join("?" for _ in page_ids)
            data_rows = conn.execute(
                f"""
                SELECT
                    t.id,
                    t.title,
                    t.artist,
                    t.album,
                    t.genre,
                    COALESCE(t.macro_genre_id, 0) AS macro_genre_id,
                    COALESCE(t.macro_genre, '') AS macro_genre,
                    COALESCE(t.clean_subgenres_json, '[]') AS clean_subgenres_json,
                    t.year,
                    t.camelot_code,
                    t.scalar_metrics_json,
                    COALESCE(t.user_play_count, 0) AS user_play_count,
                    COALESCE(t.user_rating, 0.0) AS user_rating,
                    t.last_played_at,
                    t.file_added_at,
                    COALESCE(tl.lyrics_status, CASE WHEN COALESCE(t.is_instrumental,0)=1 THEN 'instrumental' ELSE 'pending' END) AS lyrics_status,
                    COALESCE(tl.source, '') AS source,
                    COALESCE(tl.language, '') AS language,
                    COALESCE(tl.is_synced, 0) AS is_synced,
                    COALESCE(tl.llm_status, 'pending') AS llm_status,
                    tl.macro_theme_id,
                    lmt.name AS macro_theme_name,
                    lmt.color_hex AS macro_theme_color,
                    COALESCE(tl.sub_topics_json, '[]') AS sub_topics_json,
                    COALESCE(tl.summary, '') AS summary,
                    COALESCE(tl.emotional_tone, '') AS emotional_tone,
                    tl.lyric_valence,
                    tl.poetic_density,
                    COALESCE(tl.key_quote, '') AS key_quote,
                    SUBSTR(COALESCE(tl.plain_lyrics, ''), 1, 280) AS lyrics_excerpt
                FROM tracks t
                LEFT JOIN track_lyrics tl ON tl.track_id = t.id
                LEFT JOIN lyric_macro_themes lmt ON lmt.id = tl.macro_theme_id
                WHERE t.id IN ({placeholders});
                """,
                page_ids,
            ).fetchall()
            rows_by_id = {int(r["id"]): r for r in data_rows}
            ordered_rows = [rows_by_id[tid] for tid in page_ids if tid in rows_by_id]
            return total_n, ordered_rows

        try:
            total, rows = _run_query(where_sql, params)
        except sqlite3.OperationalError:
            if fts_used:
                # Fallback limpio a LIKE si FTS5 rechaza sintaxis
                like_val = f"%{q_clean}%"
                fallback_conds = [c for c in conds if "track_lyrics_fts MATCH" not in c]
                fallback_conds.append(
                    "(t.title LIKE ? OR t.artist LIKE ? OR t.album LIKE ? OR tl.plain_lyrics LIKE ? OR tl.summary LIKE ? OR tl.sub_topics_json LIKE ? OR tl.key_quote LIKE ?)"
                )
                fallback_params = params[fts_param_count:] + [like_val] * 7
                total, rows = _run_query(" AND ".join(fallback_conds), fallback_params)
            else:
                raise

        items = []
        for r in rows:
            try:
                sub_t = json.loads(r["sub_topics_json"] or "[]")
            except Exception:
                sub_t = []
            try:
                sm = json.loads(r["scalar_metrics_json"] or "{}")
            except Exception:
                sm = {}
            items.append(
                {
                    "id": int(r["id"]),
                    "title": str(r["title"] or ""),
                    "artist": str(r["artist"] or ""),
                    "album": str(r["album"] or ""),
                    "genre": str(r["genre"] or ""),
                    "macro_genre_id": int(r["macro_genre_id"] or 0),
                    "macro_genre": str(r["macro_genre"] or ""),
                    "clean_subgenres": _parse_clean_subgenres_json(r["clean_subgenres_json"]),
                    "year": r["year"],
                    "bpm": float(sm.get("bpm") or 0.0),
                    "camelot_code": str(r["camelot_code"] or ""),
                    "duration_sec": float(sm.get("duration_sec") or 0.0),
                    "user_play_count": int(r["user_play_count"] or 0),
                    "user_rating": round(float(r["user_rating"] or 0.0), 2),
                    "last_played_at": r["last_played_at"],
                    "file_added_at": r["file_added_at"],
                    "lyrics_status": str(r["lyrics_status"] or "pending"),
                    "source": str(r["source"] or ""),
                    "language": str(r["language"] or ""),
                    "is_synced": bool(int(r["is_synced"] or 0)),
                    "llm_status": str(r["llm_status"] or "pending"),
                    "macro_theme_id": r["macro_theme_id"],
                    "macro_theme_name": r["macro_theme_name"],
                    "macro_theme_color": r["macro_theme_color"],
                    "sub_topics": [str(s) for s in sub_t],
                    "summary": str(r["summary"] or ""),
                    "emotional_tone": str(r["emotional_tone"] or ""),
                    "lyric_valence": float(r["lyric_valence"]) if r["lyric_valence"] is not None else None,
                    "poetic_density": float(r["poetic_density"]) if r["poetic_density"] is not None else None,
                    "key_quote": str(r["key_quote"] or ""),
                    "lyrics_excerpt": str(r["lyrics_excerpt"] or ""),
                }
            )
        return {"total": total, "items": items}


def _extract_external_tag_list(ext_raw: Any) -> Tuple[List[str], str]:
    """Extrae lista compacta de etiquetas externas (Last.fm/MusicBrainz/AudioLLM) y resumen audio_llm."""
    if not ext_raw:
        return [], ""
    try:
        data = json.loads(ext_raw) if isinstance(ext_raw, str) else dict(ext_raw)
    except Exception:
        return [], ""
    if not isinstance(data, dict):
        return [], ""

    tags: List[str] = []
    seen: set[str] = set()

    def _add_tag(val: Any) -> None:
        s = str(val or "").strip()
        if not s or s.startswith("TestTag_"):
            return
        k = s.lower()
        if k not in seen:
            seen.add(k)
            tags.append(s)

    for ct in (data.get("combined_tags") or []):
        if isinstance(ct, dict):
            _add_tag(ct.get("name"))
        elif isinstance(ct, str):
            _add_tag(ct)

    audio_llm = data.get("audio_llm") if isinstance(data.get("audio_llm"), dict) else {}
    if audio_llm:
        _add_tag(audio_llm.get("primary_genre"))
        for sg in (audio_llm.get("subgenres") or []):
            _add_tag(sg)
        for tg in (audio_llm.get("tags") or []):
            _add_tag(tg)
        for md in (audio_llm.get("moods") or []):
            _add_tag(md)
    critique = str(audio_llm.get("critique_summary") or "").strip()
    return tags[:24], critique


def fetch_all_analyzed_lyrics_for_rag(
    db_path: Path = DB_PATH,
    include_all_completed: bool = False,
) -> List[Dict[str, Any]]:
    """Carga ligera en memoria de pistas con letras/temas y atributos acústicos para el RAG."""
    tl_where = "" if include_all_completed else "WHERE lyrics_status IN ('found', 'synced')"
    with get_db_connection(db_path) as conn:
        macro_by_id: Dict[int, Tuple[str, str]] = {
            int(mr["id"]): (str(mr["name"]), str(mr["color_hex"]))
            for mr in conn.execute("SELECT id, name, color_hex FROM lyric_macro_themes;").fetchall()
        }

        lyrics_by_track_id: Dict[int, sqlite3.Row] = {}
        for lr in conn.execute(
            f"""
            SELECT
                track_id,
                COALESCE(lyrics_status, 'pending') AS lyrics_status,
                COALESCE(language, '') AS language,
                COALESCE(llm_status, 'pending') AS llm_status,
                macro_theme_id,
                sub_topics_json,
                summary,
                emotional_tone,
                lyric_valence,
                poetic_density,
                key_quote,
                COALESCE(plain_lyrics, '') AS plain_lyrics_full,
                lyric_embedding_blob,
                lyric_chunks_json,
                lyric_chunks_embedding_blob
            FROM track_lyrics NOT INDEXED
            {tl_where};
            """
        ):
            lyrics_by_track_id[int(lr["track_id"])] = lr

        track_cursor = conn.execute(
            """
            SELECT
                id,
                title,
                artist,
                album,
                genre,
                COALESCE(macro_genre_id, 0) AS macro_genre_id,
                COALESCE(macro_genre, '') AS macro_genre,
                COALESCE(clean_subgenres_json, '[]') AS clean_subgenres_json,
                year,
                camelot_code,
                musical_key,
                is_instrumental,
                is_live,
                plex_view_count,
                last_played_at,
                file_added_at,
                scalar_metrics_json,
                external_metadata_json,
                COALESCE(user_rating, 0.0) AS user_rating,
                user_play_count,
                deep_embedding_blob
            FROM tracks NOT INDEXED
            WHERE status = 'COMPLETED';
            """
        )

        results = []
        for r in track_cursor:
            tid = int(r["id"])
            tl_row = lyrics_by_track_id.pop(tid, None)
            if not include_all_completed and tl_row is None:
                continue

            item = dict(r)
            if tl_row is not None:
                macro_theme_id = tl_row["macro_theme_id"]
                macro_pair = (
                    macro_by_id.get(int(macro_theme_id))
                    if macro_theme_id is not None
                    else None
                )
                item["lyrics_status"] = tl_row["lyrics_status"]
                item["language"] = tl_row["language"]
                item["llm_status"] = tl_row["llm_status"]
                item["macro_theme_id"] = macro_theme_id
                item["macro_theme_name"] = macro_pair[0] if macro_pair else None
                item["macro_theme_color"] = macro_pair[1] if macro_pair else None
                item["sub_topics_json"] = tl_row["sub_topics_json"]
                item["summary"] = tl_row["summary"]
                item["emotional_tone"] = tl_row["emotional_tone"]
                item["lyric_valence"] = tl_row["lyric_valence"]
                item["poetic_density"] = tl_row["poetic_density"]
                item["key_quote"] = tl_row["key_quote"]
                item["plain_lyrics_full"] = tl_row["plain_lyrics_full"]
                item["lyric_embedding_blob"] = tl_row["lyric_embedding_blob"]
                item["lyric_chunks_json"] = tl_row["lyric_chunks_json"]
                item["lyric_chunks_embedding_blob"] = tl_row["lyric_chunks_embedding_blob"]
            else:
                item["lyrics_status"] = "pending"
                item["language"] = ""
                item["llm_status"] = "pending"
                item["macro_theme_id"] = None
                item["macro_theme_name"] = None
                item["macro_theme_color"] = None
                item["sub_topics_json"] = None
                item["summary"] = ""
                item["emotional_tone"] = ""
                item["lyric_valence"] = None
                item["poetic_density"] = None
                item["key_quote"] = ""
                item["plain_lyrics_full"] = ""
                item["lyric_embedding_blob"] = None
                item["lyric_chunks_json"] = None
                item["lyric_chunks_embedding_blob"] = None
            try:
                sm = json.loads(item.pop("scalar_metrics_json") or "{}")
            except Exception:
                sm = {}
            item["user_rating"] = float(item.get("user_rating") or 0.0)
            item["macro_genre_id"] = int(item.get("macro_genre_id") or 0)
            item["macro_genre"] = str(item.get("macro_genre") or "")
            item["clean_subgenres"] = _parse_clean_subgenres_json(item.pop("clean_subgenres_json", None))
            ext_tags, audio_critique = _extract_external_tag_list(item.pop("external_metadata_json", None))
            item["external_tags"] = ext_tags
            item["audio_llm_summary"] = audio_critique
            item["is_instrumental"] = bool(int(item.get("is_instrumental") or 0)) or (
                str(item.get("lyrics_status") or "").lower() == "instrumental"
            )
            item["is_live"] = bool(int(item.get("is_live") or 0))
            item["plex_view_count"] = int(item.get("plex_view_count") or 0)
            item["bpm"] = float(sm.get("bpm") or 0.0)
            item["rms_energy_mean"] = float(sm.get("rms_energy_mean") or 0.0)
            item["spectral_centroid_mean"] = float(sm.get("spectral_centroid_mean") or 0.0)
            item["tonal_mode"] = int(round(float(sm["tonal_mode"]))) if "tonal_mode" in sm and sm["tonal_mode"] is not None else None
            item["duration_sec"] = float(sm.get("duration_sec") or 0.0)
            item["dynamic_range_db"] = (
                float(sm["dynamic_range_db"]) if sm.get("dynamic_range_db") is not None else None
            )
            item["crest_factor_db"] = (
                float(sm["crest_factor_db"]) if sm.get("crest_factor_db") is not None else None
            )
            item["lufs_integrated_approx"] = (
                float(sm["lufs_integrated_approx"]) if sm.get("lufs_integrated_approx") is not None else None
            )
            rms_spread = float(sm.get("rms_energy_p90_p10_spread") or 0.0)
            dr_raw = sm.get("dynamic_range_db")
            if dr_raw is not None and float(dr_raw) > 0.1 and rms_spread > 0.0:
                r_lin = 10.0 ** (min(float(dr_raw), 80.0) / 20.0)
                item["rms_energy_p90"] = round(rms_spread * (r_lin / (r_lin - 1.0)), 4)
            else:
                item["rms_energy_p90"] = None
            item["onset_density_per_sec"] = (
                float(sm["onset_density_per_sec"]) if sm.get("onset_density_per_sec") is not None else None
            )
            item["spectral_centroid_p90"] = (
                float(sm["spectral_centroid_p90"]) if sm.get("spectral_centroid_p90") is not None else None
            )
            item["zero_crossing_rate_mean"] = (
                float(sm["zero_crossing_rate_mean"]) if sm.get("zero_crossing_rate_mean") is not None else None
            )
            item["meter_complexity"] = (
                float(sm["meter_complexity"]) if sm.get("meter_complexity") is not None else None
            )
            item["harmonic_ratio"] = (
                float(sm["harmonic_ratio"]) if sm.get("harmonic_ratio") is not None else None
            )
            item["percussive_ratio"] = (
                float(sm["percussive_ratio"]) if sm.get("percussive_ratio") is not None else None
            )
            item["beat_stability"] = (
                float(sm["beat_stability"]) if sm.get("beat_stability") is not None else None
            )
            item["vocal_score"] = (
                float(sm["vocal_score"]) if sm.get("vocal_score") is not None else None
            )
            item["clap_temporal_variation"] = (
                float(sm["clap_temporal_variation"]) if sm.get("clap_temporal_variation") is not None else None
            )
            item["beats_per_bar"] = (
                int(round(float(sm["beats_per_bar"])))
                if sm.get("beats_per_bar") is not None
                else None
            )
            try:
                item["sub_topics"] = json.loads(item.pop("sub_topics_json") or "[]")
            except Exception:
                item["sub_topics"] = []
            plain_full = str(item.get("plain_lyrics_full") or "")
            item["plain_lyrics_full"] = plain_full
            item["plain_snippet"] = plain_full[:2000]
            for str_k in ("summary", "emotional_tone", "key_quote"):
                if item.get(str_k) is None:
                    item[str_k] = ""
            blob = item.pop("lyric_embedding_blob", None)
            item["embedding"] = np.frombuffer(blob, dtype=np.float32).copy() if blob else None

            raw_chunks_json = item.pop("lyric_chunks_json", None)
            try:
                parsed_chunks = json.loads(raw_chunks_json or "[]")
                item["lyric_chunks"] = [str(c) for c in parsed_chunks if str(c).strip()] if isinstance(parsed_chunks, list) else []
            except Exception:
                item["lyric_chunks"] = []
            c_emb_blob = item.pop("lyric_chunks_embedding_blob", None)
            n_chunks = len(item["lyric_chunks"])
            if c_emb_blob and n_chunks > 0 and len(c_emb_blob) == n_chunks * 768 * 2:
                arr_16 = np.frombuffer(c_emb_blob, dtype=np.float16).reshape(n_chunks, 768)
                item["chunk_embeddings"] = arr_16.astype(np.float32)
            else:
                item["chunk_embeddings"] = None

            c_blob = item.pop("deep_embedding_blob", None)
            if c_blob and len(c_blob) == 512 * 4:
                item["clap_embedding"] = np.frombuffer(c_blob, dtype=np.float32).copy()
            else:
                item["clap_embedding"] = None
            results.append(item)
        lyrics_by_track_id.clear()
        return results


def update_track_lyric_embeddings_batch(
    updates: List[Tuple[bytes, int]],
    db_path: Path = DB_PATH,
) -> int:
    """Actualiza en lote lyric_embedding_blob sin alterar timestamps ni invalidar cachés 3D."""
    if not updates:
        return 0

    def _write() -> None:
        with get_db_connection(db_path) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.executemany(
                    "UPDATE track_lyrics SET lyric_embedding_blob = ? WHERE track_id = ?;",
                    updates,
                )
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    _run_db_write_with_retry(_write)
    return len(updates)


def update_track_lyric_chunks_batch(
    updates: List[Tuple[str, bytes, int]],
    db_path: Path = DB_PATH,
) -> int:
    """Actualiza en lote (lyric_chunks_json, lyric_chunks_embedding_blob, track_id) sin alterar timestamps."""
    if not updates:
        return 0

    def _write() -> None:
        with get_db_connection(db_path) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.executemany(
                    "UPDATE track_lyrics SET lyric_chunks_json = ?, lyric_chunks_embedding_blob = ? WHERE track_id = ?;",
                    updates,
                )
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    _run_db_write_with_retry(_write)
    return len(updates)


def fetch_full_plain_lyrics_by_ids(
    track_ids: List[int],
    db_path: Path = DB_PATH,
) -> Dict[int, str]:
    """Recupera las letras íntegras desde SQLite para un pequeño conjunto de pistas."""
    clean_ids = [int(tid) for tid in track_ids if tid is not None][:20]
    if not clean_ids:
        return {}
    placeholders = ",".join("?" for _ in clean_ids)
    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT track_id, COALESCE(plain_lyrics, '') AS plain_lyrics FROM track_lyrics WHERE track_id IN ({placeholders});",
            clean_ids,
        ).fetchall()
        return {int(r["track_id"]): str(r["plain_lyrics"] or "") for r in rows}


def search_lyrics_fts_bm25(
    query_terms: Sequence[str],
    limit: int = 120,
    db_path: Path = DB_PATH,
) -> Dict[int, float]:
    """Busca en track_lyrics_fts devolviendo dict {track_id: score_0_a_1} vía BM25."""
    clean_terms = []
    seen = set()
    for term in query_terms:
        cleaned = re.sub(r"[^\wáéíóúñü'-]+", " ", str(term or "").strip(), flags=re.IGNORECASE).strip()
        if len(cleaned) >= 2:
            # Escapar comillas dobles FTS5
            safe = cleaned.replace('"', "")
            if safe and safe.lower() not in seen:
                seen.add(safe.lower())
                if " " in safe:
                    clean_terms.append(f'"{safe}"')
                else:
                    clean_terms.append(f'"{safe}"*')
    if not clean_terms:
        return {}
    match_expr = "{plain_lyrics summary sub_topics key_quote} : (" + " OR ".join(clean_terms[:16]) + ")"
    with get_db_connection(db_path) as conn:
        try:
            rows = conn.execute(
                """
                SELECT track_id, -bm25(track_lyrics_fts) AS rank_score
                FROM track_lyrics_fts
                WHERE track_lyrics_fts MATCH ?
                ORDER BY rank_score DESC
                LIMIT ?;
                """,
                (match_expr, max(1, min(int(limit), 500))),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
    if not rows:
        return {}
    raw_scores = [(int(r["track_id"]), max(0.0, float(r["rank_score"] or 0.0))) for r in rows]
    max_s = max((s for _, s in raw_scores), default=0.0)
    if max_s <= 1e-6:
        return {tid: 0.35 for tid, _ in raw_scores}
    return {tid: float(min(1.0, max(0.05, s / max_s))) for tid, s in raw_scores}



def fetch_tracks_for_enrichment(
    mode: str = "UNENRICHED_ONLY",
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Obtiene canciones candidatas para enriquecimiento de metadatos online.
    - UNENRICHED_ONLY: Canciones donde external_metadata_json está vacío o no tiene status ENRICHED.
    - MISSING_GENRE_ONLY: Canciones donde genre es vacío, nulo o 'Unknown'.
    - ALL_TRACKS: Todas las canciones completadas.
    """
    with get_db_connection() as conn:
        base_query = """
            SELECT id, file_path, file_name, folder_root, title, artist, album,
                   genre, year, format, external_metadata_json
            FROM tracks
            WHERE status = 'COMPLETED'
        """
        conditions = []
        if mode == "UNENRICHED_ONLY":
            conditions.append(
                "(external_metadata_json IS NULL OR external_metadata_json = '' "
                "OR external_metadata_json = '{}' "
                "OR external_metadata_json NOT LIKE '%\"status\": \"ENRICHED\"%')"
            )
        elif mode == "MISSING_GENRE_ONLY":
            conditions.append(
                "(genre IS NULL OR trim(genre) = '' OR lower(trim(genre)) = 'unknown')"
            )

        if conditions:
            base_query += " AND " + " AND ".join(conditions)

        base_query += " ORDER BY artist ASC, album ASC, id ASC"
        if limit is not None and limit > 0:
            base_query += f" LIMIT {int(limit)}"

        cursor = conn.execute(base_query)
        rows = []
        for r in cursor.fetchall():
            item = dict(r)
            try:
                item["external_metadata"] = json.loads(item.pop("external_metadata_json") or "{}")
            except Exception:
                item["external_metadata"] = {}
            rows.append(item)
        return rows


def save_track_enrichment_atomic(
    track_id: int,
    external_metadata: Dict[str, Any],
    effective_genre: Optional[str] = None,
    effective_year: Optional[int] = None,
    override_genre: bool = False,
    override_year: bool = False,
    conn: Optional[sqlite3.Connection] = None,
    auto_commit: bool = True,
) -> None:
    """Actualiza los metadatos enriquecidos de una pista preservando la procedencia."""
    now_iso = datetime.now(timezone.utc).isoformat()
    meta_json = json.dumps(external_metadata, ensure_ascii=False)

    def _exec(target_conn: sqlite3.Connection) -> None:
        genre_clause = ""
        year_clause = ""
        params: List[Any] = [meta_json]

        if effective_genre:
            if override_genre:
                genre_clause = ", genre = ?"
                params.append(effective_genre)
            else:
                genre_clause = (
                    ", genre = CASE WHEN (genre IS NULL OR trim(genre) = '' OR lower(trim(genre)) = 'unknown') "
                    "THEN ? ELSE genre END"
                )
                params.append(effective_genre)

        if effective_year and int(effective_year) > 0:
            if override_year:
                year_clause = ", year = ?"
                params.append(int(effective_year))
            else:
                year_clause = ", year = CASE WHEN (year IS NULL OR year = 0) THEN ? ELSE year END"
                params.append(int(effective_year))

        params.extend([now_iso, track_id])
        sql = f"""
            UPDATE tracks
            SET external_metadata_json = ?{genre_clause}{year_clause},
                updated_at = ?
            WHERE id = ?;
        """
        target_conn.execute(sql, tuple(params))

    if conn is not None:
        _exec(conn)
        if auto_commit:
            conn.commit()
            invalidate_enrichment_summary_cache()
    else:
        with get_db_connection() as new_conn:
            _exec(new_conn)
            new_conn.commit()
        invalidate_enrichment_summary_cache()


_ENRICHMENT_SUMMARY_CACHE: Optional[Dict[str, Any]] = None
_ENRICHMENT_SUMMARY_CACHE_TIME: float = 0.0
_ENRICHMENT_SUMMARY_CACHE_STAMP: Optional[Tuple[int, int, int, int]] = None


def invalidate_enrichment_summary_cache() -> None:
    """Invalida la caché del resumen de enriquecimiento."""
    global _ENRICHMENT_SUMMARY_CACHE, _ENRICHMENT_SUMMARY_CACHE_TIME, _ENRICHMENT_SUMMARY_CACHE_STAMP
    _ENRICHMENT_SUMMARY_CACHE = None
    _ENRICHMENT_SUMMARY_CACHE_TIME = 0.0
    _ENRICHMENT_SUMMARY_CACHE_STAMP = None


def get_enrichment_summary() -> Dict[str, Any]:
    """Devuelve un resumen del estado de enriquecimiento de la biblioteca mediante índices cubiertos."""
    global _ENRICHMENT_SUMMARY_CACHE, _ENRICHMENT_SUMMARY_CACHE_TIME, _ENRICHMENT_SUMMARY_CACHE_STAMP
    now = time.time()
    cur_stamp = get_db_file_stamp(DB_PATH)
    if _ENRICHMENT_SUMMARY_CACHE is not None:
        if (now - _ENRICHMENT_SUMMARY_CACHE_TIME) < 5.0:
            return _ENRICHMENT_SUMMARY_CACHE.copy()
        if cur_stamp == _ENRICHMENT_SUMMARY_CACHE_STAMP and (now - _ENRICHMENT_SUMMARY_CACHE_TIME) < 60.0:
            return _ENRICHMENT_SUMMARY_CACHE.copy()

    with get_db_connection() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_completed,
                SUM(CASE WHEN genre IS NOT NULL AND trim(genre) != '' AND lower(trim(genre)) != 'unknown' THEN 1 ELSE 0 END) AS has_genre_count,
                SUM(CASE WHEN year IS NOT NULL AND year > 0 THEN 1 ELSE 0 END) AS has_year_count
            FROM tracks
            WHERE status = 'COMPLETED';
            """
        ).fetchone()
        enr_row = conn.execute(
            """
            SELECT COUNT(*) AS enriched_count
            FROM tracks
            WHERE status = 'COMPLETED'
              AND instr(COALESCE(external_metadata_json, ''), '"status": "ENRICHED"') > 0;
            """
        ).fetchone()
        tot = int(row["total_completed"] or 0) if row else 0
        enr = int(enr_row["enriched_count"] or 0) if enr_row else 0
        gen = int(row["has_genre_count"] or 0) if row else 0
        yr = int(row["has_year_count"] or 0) if row else 0
        res = {
            "total_completed": tot,
            "enriched_count": enr,
            "missing_enrichment": max(0, tot - enr),
            "has_genre_count": gen,
            "missing_genre_count": max(0, tot - gen),
            "has_year_count": yr,
            "missing_year_count": max(0, tot - yr),
        }
        _ENRICHMENT_SUMMARY_CACHE = res
        _ENRICHMENT_SUMMARY_CACHE_TIME = now
        _ENRICHMENT_SUMMARY_CACHE_STAMP = cur_stamp
        return res.copy()


def search_tracks_simple(query: str, limit: int = 25) -> List[Dict[str, Any]]:
    """Búsqueda rápida en SQLite para el Laboratorio Acústico."""
    term = f"%{query.strip()}%" if query.strip() else "%"
    with get_db_connection() as conn:
        if query.strip():
            rows = conn.execute(
                """
                SELECT id, title, artist, album, genre, format, scalar_metrics_json, external_metadata_json
                FROM tracks
                WHERE status = 'COMPLETED'
                  AND (title LIKE ? OR artist LIKE ? OR album LIKE ?)
                ORDER BY artist ASC, title ASC
                LIMIT ?;
                """,
                (term, term, term, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, title, artist, album, genre, format, scalar_metrics_json, external_metadata_json
                FROM tracks
                WHERE status = 'COMPLETED'
                ORDER BY id ASC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()

        results = []
        for r in rows:
            dur = 0.0
            if r["scalar_metrics_json"]:
                try:
                    s_m = json.loads(r["scalar_metrics_json"])
                    dur = float(s_m.get("duration_sec") or 0.0)
                except Exception:
                    pass
            has_tags = False
            if r["external_metadata_json"]:
                try:
                    ext = json.loads(r["external_metadata_json"])
                    has_tags = bool(ext.get("audio_llm") or ext.get("combined_tags"))
                except Exception:
                    pass
            results.append({
                "id": r["id"],
                "title": r["title"] or "Sin Título",
                "artist": r["artist"] or "Artista Desconocido",
                "album": r["album"] or "",
                "genre": r["genre"] or "Desconocido",
                "format": r["format"] or "",
                "duration_sec": round(dur, 1),
                "has_tags": has_tags,
            })
        return results


def save_audio_llm_tags(
    track_id: int,
    tags: List[str],
    primary_genre: Optional[str] = None,
    subgenres: Optional[List[str]] = None,
    critique_summary: Optional[str] = None,
    full_response: Optional[str] = None,
    model_id: str = "qwen2_audio",
) -> None:
    """Guarda las etiquetas y análisis generados por el Audio-LLM en los metadatos de la pista."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT external_metadata_json, genre FROM tracks WHERE id = ?;", (track_id,)
        ).fetchone()
        if not row:
            raise KeyError(f"Pista con ID {track_id} no encontrada.")

        current_ext: Dict[str, Any] = {}
        if row["external_metadata_json"]:
            try:
                current_ext = json.loads(row["external_metadata_json"])
            except Exception:
                current_ext = {}

        current_genre = row["genre"] or ""

        # Actualizar sección audio_llm
        current_ext["audio_llm"] = {
            "model": model_id,
            "analyzed_at": now_iso,
            "primary_genre": primary_genre,
            "subgenres": subgenres or [],
            "tags": tags,
            "critique_summary": critique_summary,
            "full_response": full_response,
        }

        # Actualizar combined_tags
        combined = current_ext.get("combined_tags") or []
        existing_names = {t.get("name", "").strip().lower() for t in combined if isinstance(t, dict)}
        for tag_str in tags:
            clean_tag = tag_str.strip()
            if clean_tag and clean_tag.lower() not in existing_names:
                combined.append({
                    "name": clean_tag,
                    "source": "audio_llm",
                    "weight": 1.0,
                })
                existing_names.add(clean_tag.lower())
        current_ext["combined_tags"] = combined

        # Actualizar género si no tenía o es desconocido
        effective_genre = current_genre
        genre_clause = ""
        params: List[Any] = [json.dumps(current_ext, ensure_ascii=False)]

        if primary_genre and (not current_genre or current_genre.strip().lower() in ("unknown", "desconocido", "")):
            genre_clause = ", genre = ?"
            params.append(primary_genre)
            effective_genre = primary_genre

        params.extend([now_iso, track_id])
        conn.execute(
            f"""
            UPDATE tracks
            SET external_metadata_json = ?{genre_clause},
                updated_at = ?
            WHERE id = ?;
            """,
            tuple(params),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Helpers de Last.fm: Matching Tolerante, Scrobbles & Overlay Plex/Last.fm
# ---------------------------------------------------------------------------

_LASTFM_BRACKET_EDITION_RE = re.compile(
    r"\s*[\(\[][^)\]]*(?:"
    r"remaster(?:ed)?|deluxe|bonus|anniversary|expanded|special\s*edition|re-?issue|edition|version|mix|edit|"
    r"live|acoustic|demo|explicit|clean|mono|stereo|instrumental|soundtrack|ost|feat\.?|ft\.?|with|"
    r"(?:19|20)\d{2}"
    r")[^)\]]*[\)\]]",
    re.IGNORECASE,
)
_LASTFM_DASH_EDITION_RE = re.compile(
    r"\s+[-–—]\s+(?:"
    r"(?:(?:\d{4}\s+)?remaster(?:ed)?(?:\s*\d{4})?)|"
    r"(?:single|album|radio|extended|original|deluxe|acoustic|live|bonus|instrumental|clean|explicit)"
    r"(?:\s+(?:version|edit|mix|track|remaster(?:ed)?))?"
    r")\s*$",
    re.IGNORECASE,
)
_LASTFM_FEAT_INLINE_RE = re.compile(r"\s+(?:feat\.?|ft\.?)\s+.*$", re.IGNORECASE)
_LASTFM_NON_ALNUM_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_lastfm_text(text: str, strip_editions: bool = False) -> str:
    """Normaliza artista o título para matching tolerante (sin tildes, minúsculas, opcional sin sufijos de edición)."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    if strip_editions:
        stripped = _LASTFM_BRACKET_EDITION_RE.sub("", raw)
        stripped = _LASTFM_DASH_EDITION_RE.sub("", stripped)
        stripped = _LASTFM_FEAT_INLINE_RE.sub("", stripped).strip()
        if stripped:
            raw = stripped
    decomposed = unicodedata.normalize("NFKD", raw)
    no_diacritics = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = no_diacritics.lower().replace("&", " and ")
    alnum = _LASTFM_NON_ALNUM_RE.sub(" ", lowered)
    return re.sub(r"\s+", " ", alnum).strip()


def _extract_lead_artist_variants(artist: str) -> List[str]:
    """Devuelve variantes de artista principal (completo y primer artista antes de ';', '/' o 'feat.')."""
    raw = str(artist or "").strip()
    if not raw:
        return []
    variants = [raw]
    if ";" in raw:
        lead = raw.split(";", 1)[0].strip()
        if lead and lead not in variants:
            variants.append(lead)
    lead_feat = _LASTFM_FEAT_INLINE_RE.sub("", raw).strip()
    if lead_feat and lead_feat not in variants:
        variants.append(lead_feat)
    if ";" in lead_feat:
        lead2 = lead_feat.split(";", 1)[0].strip()
        if lead2 and lead2 not in variants:
            variants.append(lead2)
    return variants


def build_local_tracks_matcher_index(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Construye índice en memoria para matching O(1) y fallback fuzzy por artista."""
    exact_map: Dict[Tuple[str, str], int] = {}
    canonical_map: Dict[Tuple[str, str], int] = {}
    by_artist: Dict[str, List[Tuple[str, int]]] = {}
    seen_artist_track: set = set()

    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, artist, title, file_name
            FROM tracks
            ORDER BY CASE WHEN status = 'COMPLETED' THEN 0 ELSE 1 END ASC, id ASC;
            """
        ).fetchall()

    for row in rows:
        tid = int(row["id"])
        artist_raw = str(row["artist"] or "").strip()
        title_raw = str(row["title"] or "").strip()
        if not title_raw:
            title_raw = Path(str(row["file_name"] or "")).stem

        if not artist_raw or not title_raw:
            continue

        norm_title = normalize_lastfm_text(title_raw, strip_editions=False)
        stripped_title = normalize_lastfm_text(title_raw, strip_editions=True)
        if not norm_title:
            continue

        for art_var in _extract_lead_artist_variants(artist_raw):
            norm_art = normalize_lastfm_text(art_var, strip_editions=False)
            stripped_art = normalize_lastfm_text(art_var, strip_editions=True)
            if not norm_art:
                continue

            exact_map.setdefault((norm_art, norm_title), tid)
            if stripped_art and stripped_title:
                canonical_map.setdefault((stripped_art, stripped_title), tid)

            cand_title = stripped_title or norm_title
            for art_key in {norm_art, stripped_art}:
                if not art_key:
                    continue
                pair_id = (art_key, tid)
                if pair_id not in seen_artist_track:
                    seen_artist_track.add(pair_id)
                    by_artist.setdefault(art_key, []).append((cand_title, tid))

    return {
        "exact_map": exact_map,
        "canonical_map": canonical_map,
        "by_artist": by_artist,
    }


def match_track_in_index(
    artist: str,
    title: str,
    matcher_index: Dict[str, Any],
) -> Optional[int]:
    """Empareja (artista, título) contra el índice local en 3 niveles: exacto, canónico y fuzzy por artista."""
    if not artist or not title:
        return None

    exact_map: Dict[Tuple[str, str], int] = matcher_index.get("exact_map", {})
    canonical_map: Dict[Tuple[str, str], int] = matcher_index.get("canonical_map", {})
    by_artist: Dict[str, List[Tuple[str, int]]] = matcher_index.get("by_artist", {})

    norm_title = normalize_lastfm_text(title, strip_editions=False)
    stripped_title = normalize_lastfm_text(title, strip_editions=True)
    if not norm_title:
        return None

    art_variants = _extract_lead_artist_variants(artist)
    norm_arts: List[str] = []
    stripped_arts: List[str] = []
    for av in art_variants:
        na = normalize_lastfm_text(av, strip_editions=False)
        sa = normalize_lastfm_text(av, strip_editions=True)
        if na and na not in norm_arts:
            norm_arts.append(na)
        if sa and sa not in stripped_arts:
            stripped_arts.append(sa)

    # Nivel 1: Exacto normalizado
    for na in norm_arts:
        hit = exact_map.get((na, norm_title))
        if hit is not None:
            return hit

    # Nivel 2: Canónico sin sufijos de edición/remaster/feat
    target_canon_title = stripped_title or norm_title
    for sa in stripped_arts or norm_arts:
        hit = canonical_map.get((sa, target_canon_title))
        if hit is not None:
            return hit

    # Nivel 3: Fuzzy matching controlado por artista (>= 0.88)
    if len(target_canon_title) < 3:
        return None

    best_tid: Optional[int] = None
    best_ratio = 0.0
    checked_artists: set = set()
    for art_key in norm_arts + stripped_arts:
        if art_key in checked_artists:
            continue
        checked_artists.add(art_key)
        candidates = by_artist.get(art_key)
        if not candidates:
            continue
        for cand_title, tid in candidates:
            if not cand_title or len(cand_title) < 3:
                continue
            # Filtro rápido de longitud para evitar comparaciones innecesarias
            len_max = max(len(target_canon_title), len(cand_title))
            if abs(len(target_canon_title) - len(cand_title)) / len_max > 0.25:
                continue
            ratio = SequenceMatcher(None, target_canon_title, cand_title).ratio()
            if ratio >= 0.88 and ratio > best_ratio:
                best_ratio = ratio
                best_tid = tid

    return best_tid


def get_lastfm_max_scrobble_epoch(db_path: Path = DB_PATH) -> int:
    """Devuelve el timestamp epoch más reciente guardado en user_scrobbles."""
    try:
        with get_db_connection(db_path) as conn:
            row = conn.execute("SELECT COALESCE(MAX(timestamp_epoch), 0) FROM user_scrobbles;").fetchone()
            return int(row[0] or 0) if row else 0
    except sqlite3.OperationalError:
        return 0


def save_lastfm_scrobbles_batch(
    scrobbles: List[Dict[str, Any]],
    db_path: Path = DB_PATH,
) -> Tuple[int, int]:
    """Inserta un lote de scrobbles de forma idempotente y devuelve (insertados_nuevos, con_match_local)."""
    if not scrobbles:
        return (0, 0)
    now_iso = datetime.now(timezone.utc).isoformat()
    rows = []
    matched_in_batch = 0
    for sc in scrobbles:
        tid = sc.get("track_id")
        if tid is not None:
            matched_in_batch += 1
        raw_traza_sc_id = sc.get("traza_scrobble_id")
        traza_sc_id = int(raw_traza_sc_id) if raw_traza_sc_id is not None else None
        rows.append(
            (
                tid,
                str(sc.get("artist") or ""),
                str(sc.get("track_title") or ""),
                str(sc.get("album") or ""),
                int(sc.get("timestamp_epoch") or 0),
                str(sc.get("timestamp_iso") or ""),
                traza_sc_id,
                now_iso,
            )
        )

    with get_db_connection(db_path) as conn:
        before = conn.total_changes
        conn.executemany(
            """
            INSERT INTO user_scrobbles (
                track_id, artist, track_title, album, timestamp_epoch, timestamp_iso, traza_scrobble_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(timestamp_epoch, artist COLLATE NOCASE, track_title COLLATE NOCASE)
            DO UPDATE SET
                album = CASE WHEN excluded.album != '' THEN excluded.album ELSE user_scrobbles.album END,
                artist = excluded.artist,
                track_title = excluded.track_title,
                track_id = COALESCE(excluded.track_id, user_scrobbles.track_id),
                traza_scrobble_id = COALESCE(excluded.traza_scrobble_id, user_scrobbles.traza_scrobble_id)
            WHERE
                user_scrobbles.album IS NOT (CASE WHEN excluded.album != '' THEN excluded.album ELSE user_scrobbles.album END)
                OR user_scrobbles.artist != excluded.artist
                OR user_scrobbles.track_title != excluded.track_title
                OR (user_scrobbles.track_id IS NULL AND excluded.track_id IS NOT NULL)
                OR (user_scrobbles.traza_scrobble_id IS NULL AND excluded.traza_scrobble_id IS NOT NULL);
            """,
            rows,
        )
        inserted = max(0, conn.total_changes - before)
        conn.commit()
    return (inserted, matched_in_batch)


def reconcile_lastfm_scrobbles_window(
    fetched_keys: Set[Tuple[int, str, str]],
    from_epoch: Optional[int],
    to_epoch: int,
    db_path: Path = DB_PATH,
) -> int:
    """
    Elimina scrobbles obsoletos (editados o borrados en Last.fm) dentro de la ventana
    [from_epoch, to_epoch] sin tocar registros anteriores a from_epoch.
    """
    with get_db_connection(db_path) as conn:
        if from_epoch is not None:
            rows = conn.execute(
                """
                SELECT id, timestamp_epoch, artist, track_title
                FROM user_scrobbles
                WHERE timestamp_epoch >= ? AND timestamp_epoch <= ?;
                """,
                (int(from_epoch), int(to_epoch)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, timestamp_epoch, artist, track_title
                FROM user_scrobbles
                WHERE timestamp_epoch <= ?;
                """,
                (int(to_epoch),),
            ).fetchall()

        stale_ids = [
            int(r["id"])
            for r in rows
            if (
                int(r["timestamp_epoch"]),
                str(r["artist"] or "").strip(),
                str(r["track_title"] or "").strip(),
            )
            not in fetched_keys
        ]

        if stale_ids:
            for idx in range(0, len(stale_ids), 500):
                chunk = stale_ids[idx : idx + 500]
                placeholders = ",".join("?" for _ in chunk)
                conn.execute(
                    f"DELETE FROM user_scrobbles WHERE id IN ({placeholders});",
                    chunk,
                )
            conn.commit()

    return len(stale_ids)


def recalculate_and_relink_lastfm_stats(
    relink_orphans: bool = True,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    """
    Re-vincula scrobbles huérfanos contra tracks y recalcula user_play_count
    y last_played_at de forma atómica en SQLite (sin alterar user_rating de Plex).
    """
    relinked_scrobbles = 0

    matcher_index = build_local_tracks_matcher_index(db_path) if relink_orphans else None

    def _write() -> int:
        local_relinked = 0
        with get_db_connection(db_path) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                if matcher_index is not None:
                    orphan_sc = conn.execute(
                        """
                        SELECT DISTINCT artist, track_title
                        FROM user_scrobbles
                        WHERE track_id IS NULL;
                        """
                    ).fetchall()
                    sc_updates: List[Tuple[int, str, str]] = []
                    for r in orphan_sc:
                        art = str(r["artist"] or "")
                        tit = str(r["track_title"] or "")
                        tid = match_track_in_index(art, tit, matcher_index)
                        if tid is not None:
                            sc_updates.append((tid, art, tit))
                    if sc_updates:
                        before = conn.total_changes
                        conn.executemany(
                            """
                            UPDATE user_scrobbles
                            SET track_id = ?
                            WHERE track_id IS NULL AND artist = ? AND track_title = ?;
                            """,
                            sc_updates,
                        )
                        local_relinked = max(0, conn.total_changes - before)

                # Recalcular métricas agregadas de reproducciones sobre tracks
                conn.execute("UPDATE tracks SET user_play_count = 0, last_played_at = NULL;")

                play_rows = conn.execute(
                    """
                    SELECT track_id, COUNT(*) AS cnt, MAX(timestamp_iso) AS max_iso
                    FROM user_scrobbles
                    WHERE track_id IS NOT NULL
                    GROUP BY track_id;
                    """
                ).fetchall()
                if play_rows:
                    conn.executemany(
                        "UPDATE tracks SET user_play_count = ?, last_played_at = ? WHERE id = ?;",
                        [(int(r["cnt"]), r["max_iso"], int(r["track_id"])) for r in play_rows],
                    )

                conn.commit()
                return local_relinked
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    relinked_scrobbles = _run_db_write_with_retry(_write)

    invalidate_lastfm_overlay_cache()
    summary = get_lastfm_summary(db_path)
    summary["relinked_scrobbles"] = relinked_scrobbles
    return summary


def get_lastfm_summary(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Devuelve estadísticas consolidadas de scrobbles de Last.fm en SQLite."""
    global _LASTFM_SUMMARY_CACHE, _LASTFM_SUMMARY_CACHE_TIME, _LASTFM_SUMMARY_CACHE_STAMP
    now = time.time()
    use_cache = (db_path == DB_PATH)
    cur_stamp = get_db_file_stamp(db_path) if use_cache else None
    if use_cache and _LASTFM_SUMMARY_CACHE is not None:
        if (now - _LASTFM_SUMMARY_CACHE_TIME) < 2.5:
            return _LASTFM_SUMMARY_CACHE.copy()
        if cur_stamp == _LASTFM_SUMMARY_CACHE_STAMP and (now - _LASTFM_SUMMARY_CACHE_TIME) < 60.0:
            return _LASTFM_SUMMARY_CACHE.copy()

    try:
        with get_db_connection(db_path) as conn:
            sc_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_scrobbles,
                    COALESCE(SUM(CASE WHEN track_id IS NOT NULL THEN 1 ELSE 0 END), 0) AS matched_scrobbles,
                    COALESCE(MAX(timestamp_iso), '') AS last_scrobble_at
                FROM user_scrobbles;
                """
            ).fetchone()
            tr_row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN COALESCE(user_play_count, 0) > 0 THEN 1 ELSE 0 END), 0) AS tracks_with_plays
                FROM tracks
                WHERE status = 'COMPLETED';
                """
            ).fetchone()

            last_sync_row = conn.execute(
                "SELECT value FROM app_settings WHERE key = 'lastfm_last_sync_at';"
            ).fetchone()
            last_sync_at = str(last_sync_row[0]) if last_sync_row and last_sync_row[0] else None

        total_sc = int(sc_row["total_scrobbles"] or 0) if sc_row else 0
        matched_sc = int(sc_row["matched_scrobbles"] or 0) if sc_row else 0
        res = {
            "total_scrobbles": total_sc,
            "matched_scrobbles": matched_sc,
            "unmatched_scrobbles": max(0, total_sc - matched_sc),
            "tracks_with_plays": int(tr_row["tracks_with_plays"] or 0) if tr_row else 0,
            "last_scrobble_at": (str(sc_row["last_scrobble_at"]) or None) if sc_row else None,
            "last_sync_at": last_sync_at,
        }
        if use_cache:
            _LASTFM_SUMMARY_CACHE = res
            _LASTFM_SUMMARY_CACHE_TIME = now
            _LASTFM_SUMMARY_CACHE_STAMP = cur_stamp
        return res.copy()
    except sqlite3.OperationalError:
        return {
            "total_scrobbles": 0,
            "matched_scrobbles": 0,
            "unmatched_scrobbles": 0,
            "tracks_with_plays": 0,
            "last_scrobble_at": None,
            "last_sync_at": None,
        }


def fetch_track_recent_scrobbles(
    track_id: int,
    limit: int = 12,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Devuelve las últimas reproducciones registradas para una pista específica."""
    try:
        with get_db_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp_epoch, timestamp_iso, album
                FROM user_scrobbles
                WHERE track_id = ?
                ORDER BY timestamp_epoch DESC
                LIMIT ?;
                """,
                (track_id, max(1, min(50, int(limit)))),
            ).fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "timestamp_epoch": int(r["timestamp_epoch"]),
                    "timestamp_iso": str(r["timestamp_iso"] or ""),
                    "album": str(r["album"] or ""),
                }
                for r in rows
            ]
    except sqlite3.OperationalError:
        return []


def _ymd_bounds_to_epoch(
    start_ymd: Optional[str] = None,
    end_ymd: Optional[str] = None,
) -> Tuple[Optional[int], Optional[int]]:
    """Convierte límites 'YYYY-MM-DD' en epochs UTC de inicio (00:00:00) y fin (23:59:59)."""
    def _parse_bound(raw: Optional[str], end_of_day: bool) -> Optional[int]:
        if not raw:
            return None
        s = str(raw).strip()[:10]
        parts = s.split("-")
        if len(parts) != 3:
            return None
        try:
            yr = int(parts[0])
            mo = max(1, min(12, int(parts[1])))
            max_day = calendar.monthrange(yr, mo)[1]
            dy = max(1, min(max_day, int(parts[2])))
            dt = datetime(
                yr, mo, dy,
                23 if end_of_day else 0,
                59 if end_of_day else 0,
                59 if end_of_day else 0,
                tzinfo=timezone.utc,
            )
            return int(dt.timestamp())
        except Exception:
            return None

    return _parse_bound(start_ymd, False), _parse_bound(end_ymd, True)


def fetch_scrobble_counts_by_track_in_range(
    start_ymd: Optional[str] = None,
    end_ymd: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> Dict[int, Dict[str, Any]]:
    """Agrega scrobbles cronológicos reales de user_scrobbles por track_id dentro de un rango de fechas."""
    start_ep, end_ep = _ymd_bounds_to_epoch(start_ymd, end_ymd)
    if start_ymd and start_ep is None:
        return {}
    if end_ymd and end_ep is None:
        return {}
    clauses = ["track_id IS NOT NULL"]
    params: List[Any] = []
    if start_ep is not None:
        clauses.append("timestamp_epoch >= ?")
        params.append(start_ep)
    if end_ep is not None:
        clauses.append("timestamp_epoch <= ?")
        params.append(end_ep)
    where_sql = " AND ".join(clauses)
    try:
        with get_db_connection(db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT
                    track_id,
                    COUNT(*) AS period_plays,
                    MIN(substr(timestamp_iso, 1, 10)) AS first_played_in_period,
                    MAX(substr(timestamp_iso, 1, 10)) AS last_played_in_period
                FROM user_scrobbles
                WHERE {where_sql}
                GROUP BY track_id;
                """,
                tuple(params),
            ).fetchall()
            out: Dict[int, Dict[str, Any]] = {}
            for r in rows:
                tid = int(r["track_id"])
                out[tid] = {
                    "period_plays": int(r["period_plays"] or 0),
                    "first_played_in_period": str(r["first_played_in_period"] or ""),
                    "last_played_in_period": str(r["last_played_in_period"] or ""),
                }
            return out
    except sqlite3.OperationalError:
        return {}


def fetch_scrobble_monthly_peaks(
    limit: int = 12,
    exclude_current_month: bool = True,
    min_scrobbles: int = 15,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Devuelve los meses con mayor actividad de scrobbles emparejados en user_scrobbles."""
    lim = max(1, min(36, int(limit)))
    min_sc = max(1, int(min_scrobbles))
    cur_month = datetime.now(timezone.utc).strftime("%Y-%m")
    extra_clause = " AND substr(timestamp_iso, 1, 7) != ?" if exclude_current_month else ""
    params: List[Any] = [cur_month] if exclude_current_month else []
    params.extend([min_sc, lim])
    try:
        with get_db_connection(db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT
                    substr(timestamp_iso, 1, 7) AS month,
                    COUNT(*) AS scrobbles,
                    COUNT(DISTINCT track_id) AS unique_tracks
                FROM user_scrobbles
                WHERE track_id IS NOT NULL
                  AND length(timestamp_iso) >= 7{extra_clause}
                GROUP BY month
                HAVING scrobbles >= ?
                ORDER BY scrobbles DESC, month DESC
                LIMIT ?;
                """,
                tuple(params),
            ).fetchall()
            return [
                {
                    "month": str(r["month"]),
                    "scrobbles": int(r["scrobbles"] or 0),
                    "unique_tracks": int(r["unique_tracks"] or 0),
                }
                for r in rows
            ]
    except sqlite3.OperationalError:
        return []


def get_lastfm_overlay_signature(db_path: Path = DB_PATH) -> Tuple[int, int, int, str, int, str]:
    """Firma ligera para detectar cambios en escuchas Last.fm, estrellas Plex o fechas file_added_at sin invalidar cachés acústicas 3D."""
    global _LASTFM_OVERLAY_SIG_CACHE, _LASTFM_OVERLAY_SIG_CACHE_TIME
    now = time.time()
    use_cache = (db_path == DB_PATH)
    if use_cache and _LASTFM_OVERLAY_SIG_CACHE is not None and (now - _LASTFM_OVERLAY_SIG_CACHE_TIME) < 3.0:
        return _LASTFM_OVERLAY_SIG_CACHE
    try:
        with get_db_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(COALESCE(user_play_count, 0)), 0),
                    CAST(ROUND(COALESCE(SUM(COALESCE(user_rating, 0.0)), 0.0) * 100) AS INTEGER),
                    COALESCE(SUM(CASE WHEN COALESCE(user_rating, 0.0) > 0 THEN 1 ELSE 0 END), 0),
                    COALESCE(MAX(last_played_at), ''),
                    COALESCE(SUM(CASE WHEN file_added_at IS NOT NULL AND TRIM(file_added_at) != '' THEN 1 ELSE 0 END), 0),
                    COALESCE(MAX(file_added_at), '')
                FROM tracks
                WHERE status = 'COMPLETED';
                """
            ).fetchone()
            res = (
                (0, 0, 0, "", 0, "")
                if not row
                else (
                    int(row[0] or 0),
                    int(row[1] or 0),
                    int(row[2] or 0),
                    str(row[3] or ""),
                    int(row[4] or 0),
                    str(row[5] or ""),
                )
            )
            if use_cache:
                _LASTFM_OVERLAY_SIG_CACHE = res
                _LASTFM_OVERLAY_SIG_CACHE_TIME = now
            return res
    except sqlite3.OperationalError:
        return (0, 0, 0, "", 0, "")


def fetch_lastfm_overlay_map(db_path: Path = DB_PATH) -> Dict[int, Dict[str, Any]]:
    """Mapa compacto track_id -> métricas de escucha Last.fm, estrellas Plex y file_added_at para superponer en la galaxia 3D."""
    result: Dict[int, Dict[str, Any]] = {}
    try:
        with get_db_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT
                    id,
                    COALESCE(user_play_count, 0) AS user_play_count,
                    COALESCE(user_rating, 0.0) AS user_rating,
                    last_played_at,
                    file_added_at
                FROM tracks
                WHERE status = 'COMPLETED'
                  AND (
                      COALESCE(user_play_count, 0) > 0
                      OR COALESCE(user_rating, 0.0) > 0
                      OR last_played_at IS NOT NULL
                      OR file_added_at IS NOT NULL
                  );
                """
            ).fetchall()
            for r in rows:
                result[int(r["id"])] = {
                    "user_play_count": int(r["user_play_count"] or 0),
                    "user_rating": round(float(r["user_rating"] or 0.0), 2),
                    "last_played_at": r["last_played_at"],
                    "file_added_at": r["file_added_at"],
                }
    except sqlite3.OperationalError:
        return {}
    return result


def get_lastfm_graph_rag_signature(db_path: Path = DB_PATH) -> Tuple[int, int]:
    """Firma ligera del grafo colaborativo Last.fm (artistas y pistas similares) para hot-sync en RAG."""
    global _LASTFM_GRAPH_RAG_SIG_CACHE, _LASTFM_GRAPH_RAG_SIG_CACHE_TIME
    now = time.time()
    use_cache = (db_path == DB_PATH)
    if use_cache and _LASTFM_GRAPH_RAG_SIG_CACHE is not None and (now - _LASTFM_GRAPH_RAG_SIG_CACHE_TIME) < 3.0:
        return _LASTFM_GRAPH_RAG_SIG_CACHE
    try:
        with get_db_connection(db_path) as conn:
            a_row = conn.execute("SELECT COUNT(*) FROM lastfm_similar_artists;").fetchone()
            t_row = conn.execute("SELECT COUNT(*) FROM lastfm_similar_tracks;").fetchone()
            res = (
                int(a_row[0] or 0) if a_row else 0,
                int(t_row[0] or 0) if t_row else 0,
            )
            if use_cache:
                _LASTFM_GRAPH_RAG_SIG_CACHE = res
                _LASTFM_GRAPH_RAG_SIG_CACHE_TIME = now
            return res
    except sqlite3.OperationalError:
        return (0, 0)


def fetch_local_lastfm_graph_edges(
    db_path: Path = DB_PATH,
    min_score: float = 0.15,
) -> Dict[str, List[Tuple[Any, ...]]]:
    """Lee aristas del grafo colaborativo Last.fm (artistas y pistas similares) tolerando tablas vacías."""
    artist_edges: List[Tuple[str, str, float]] = []
    track_edges: List[Tuple[str, str, str, str, float]] = []
    min_sc = max(0.0, float(min_score))
    try:
        with get_db_connection(db_path) as conn:
            a_rows = conn.execute(
                """
                SELECT seed_artist_norm, similar_artist_norm, match_score
                FROM lastfm_similar_artists
                WHERE match_score >= ?
                ORDER BY match_score DESC;
                """,
                (min_sc,),
            ).fetchall()
            artist_edges = [
                (str(r[0] or ""), str(r[1] or ""), float(r[2] or 0.0))
                for r in a_rows
                if r[0] and r[1]
            ]
            t_rows = conn.execute(
                """
                SELECT seed_artist_norm, seed_title_norm, similar_artist_norm, similar_title_norm, match_score
                FROM lastfm_similar_tracks
                WHERE match_score >= ?
                ORDER BY match_score DESC;
                """,
                (min_sc,),
            ).fetchall()
            track_edges = [
                (
                    str(r[0] or ""),
                    str(r[1] or ""),
                    str(r[2] or ""),
                    str(r[3] or ""),
                    float(r[4] or 0.0),
                )
                for r in t_rows
                if r[0] and r[1] and r[2] and r[3]
            ]
    except sqlite3.OperationalError:
        return {"artist_edges": [], "track_edges": []}
    return {"artist_edges": artist_edges, "track_edges": track_edges}


# ---------------------------------------------------------------------------
# Helpers de Plex Media Server: Matching por Ruta + Metadatos y Estrellas (TASK-039)
# ---------------------------------------------------------------------------

_UNC_DRIVE_PATH_RE = re.compile(r"^//[^/]+/([a-z])(?:\$)?/(.+)$")
_WIN_DRIVE_PATH_RE = re.compile(r"^([a-z]):/(.+)$")


def normalize_plex_path(raw_path: str) -> Dict[str, str]:
    """
    Normaliza una ruta local, Windows o UNC/SMB para cruce exacto entre Plex y SQLite.
    Traduce automáticamente rutas UNC de unidad compartida (ej. //nas-local/d/Music/...)
    a su equivalente local (d:/music/...).
    """
    raw = str(raw_path or "").strip()
    if not raw:
        return {"canonical": "", "drive_equiv": "", "tail2": "", "filename": ""}

    slash_norm = raw.replace("\\", "/")
    is_unc = slash_norm.startswith("//")
    if is_unc:
        body = re.sub(r"/+", "/", slash_norm.lstrip("/"))
        canon = f"//{body}".lower()
    else:
        canon = re.sub(r"/+", "/", slash_norm).lower()

    drive_equiv = ""
    m_unc = _UNC_DRIVE_PATH_RE.match(canon)
    if m_unc:
        drive_equiv = f"{m_unc.group(1)}:/{m_unc.group(2)}"
    else:
        m_win = _WIN_DRIVE_PATH_RE.match(canon)
        if m_win:
            drive_equiv = canon

    parts = [p for p in canon.split("/") if p]
    filename = parts[-1] if parts else ""
    tail2 = f"{parts[-2]}/{parts[-1]}" if len(parts) >= 2 else filename

    return {
        "canonical": canon,
        "drive_equiv": drive_equiv,
        "tail2": tail2,
        "filename": filename,
    }


def build_local_plex_matcher_index(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Construye índice O(1) para emparejar pistas de Plex prioritariamente por ruta y con fallback por metadatos."""
    by_canonical_path: Dict[str, int] = {}
    by_drive_path: Dict[str, int] = {}
    tail2_candidates: Dict[str, List[int]] = {}
    filename_candidates: Dict[str, List[int]] = {}
    by_artist_album_title: Dict[Tuple[str, str, str], int] = {}

    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, file_path, file_name, artist, album, title
            FROM tracks
            ORDER BY CASE WHEN status = 'COMPLETED' THEN 0 ELSE 1 END ASC, id ASC;
            """
        ).fetchall()

    for row in rows:
        tid = int(row["id"])
        f_path = str(row["file_path"] or "").strip()
        p_info = normalize_plex_path(f_path)
        if p_info["canonical"]:
            by_canonical_path.setdefault(p_info["canonical"], tid)
        if p_info["drive_equiv"]:
            by_drive_path.setdefault(p_info["drive_equiv"], tid)
        if p_info["tail2"]:
            tail2_candidates.setdefault(p_info["tail2"], []).append(tid)
        if p_info["filename"]:
            filename_candidates.setdefault(p_info["filename"], []).append(tid)

        artist_raw = str(row["artist"] or "").strip()
        album_raw = str(row["album"] or "").strip()
        title_raw = str(row["title"] or "").strip() or Path(str(row["file_name"] or "")).stem
        if artist_raw and album_raw and title_raw:
            norm_title = normalize_lastfm_text(title_raw, strip_editions=False)
            norm_album = normalize_lastfm_text(album_raw, strip_editions=False)
            if norm_title and norm_album:
                for art_var in _extract_lead_artist_variants(artist_raw):
                    norm_art = normalize_lastfm_text(art_var, strip_editions=False)
                    if norm_art:
                        by_artist_album_title.setdefault((norm_art, norm_album, norm_title), tid)

    by_tail2_unique = {k: tids[0] for k, tids in tail2_candidates.items() if len(tids) == 1}
    by_filename_unique = {k: tids[0] for k, tids in filename_candidates.items() if len(tids) == 1}
    meta_index = build_local_tracks_matcher_index(db_path)

    return {
        "by_canonical_path": by_canonical_path,
        "by_drive_path": by_drive_path,
        "by_tail2_unique": by_tail2_unique,
        "by_filename_unique": by_filename_unique,
        "by_artist_album_title": by_artist_album_title,
        "meta_index": meta_index,
    }


def match_plex_track_in_index(
    file_path: str,
    artist: str,
    album: str,
    title: str,
    matcher_index: Dict[str, Any],
) -> Tuple[Optional[int], str]:
    """
    Empareja una pista de Plex contra el catálogo local en 4 niveles:
    1) Ruta exacta/canónica y traducción UNC <-> unidad local
    2) Sufijo único (carpeta_padre/archivo o nombre de archivo único)
    3) Metadatos normalizados (artista + álbum + título)
    4) Fallback por (artista + título) exacto/canónico/fuzzy (>= 0.88)
    """
    p_info = normalize_plex_path(file_path)
    if p_info["canonical"]:
        hit = matcher_index.get("by_canonical_path", {}).get(p_info["canonical"])
        if hit is not None:
            return hit, "path_exact"
    if p_info["drive_equiv"]:
        hit = matcher_index.get("by_drive_path", {}).get(p_info["drive_equiv"])
        if hit is not None:
            return hit, "path_unc_drive"
    if p_info["tail2"]:
        hit = matcher_index.get("by_tail2_unique", {}).get(p_info["tail2"])
        if hit is not None:
            return hit, "path_tail"
    if p_info["filename"]:
        hit = matcher_index.get("by_filename_unique", {}).get(p_info["filename"])
        if hit is not None:
            return hit, "path_tail"

    if artist and album and title:
        norm_album = normalize_lastfm_text(album, strip_editions=False)
        norm_title = normalize_lastfm_text(title, strip_editions=False)
        if norm_album and norm_title:
            aat_map = matcher_index.get("by_artist_album_title", {})
            for art_var in _extract_lead_artist_variants(artist):
                norm_art = normalize_lastfm_text(art_var, strip_editions=False)
                if norm_art:
                    hit = aat_map.get((norm_art, norm_album, norm_title))
                    if hit is not None:
                        return hit, "metadata_album"

    meta_hit = match_track_in_index(artist, title, matcher_index.get("meta_index", {}))
    if meta_hit is not None:
        return meta_hit, "metadata_fuzzy"

    return None, "none"


def save_plex_ratings_batch(
    items: List[Dict[str, Any]],
    db_path: Path = DB_PATH,
) -> Tuple[int, int]:
    """Inserta o actualiza un lote de valoraciones de Plex en user_plex_ratings."""
    if not items:
        return (0, 0)
    now_iso = datetime.now(timezone.utc).isoformat()
    rows = []
    matched_cnt = 0
    for it in items:
        tid = it.get("track_id")
        if tid is not None:
            matched_cnt += 1
        f_path = str(it.get("file_path") or "").strip()
        p_norm = normalize_plex_path(f_path)["canonical"]
        rows.append(
            (
                tid,
                str(it.get("plex_key") or ""),
                f_path,
                p_norm,
                str(it.get("artist") or "").strip(),
                str(it.get("album") or "").strip(),
                str(it.get("track_title") or "").strip(),
                round(max(0.0, min(5.0, float(it.get("user_rating") or 0.0))), 2),
                max(0, int(it.get("view_count") or 0)),
                it.get("last_viewed_at") or None,
                now_iso,
            )
        )

    with get_db_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO user_plex_ratings (
                track_id, plex_key, file_path, file_path_norm,
                artist, album, track_title,
                user_rating, view_count, last_viewed_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(plex_key) DO UPDATE SET
                track_id = COALESCE(excluded.track_id, user_plex_ratings.track_id),
                file_path = CASE WHEN excluded.file_path != '' THEN excluded.file_path ELSE user_plex_ratings.file_path END,
                file_path_norm = CASE WHEN excluded.file_path_norm != '' THEN excluded.file_path_norm ELSE user_plex_ratings.file_path_norm END,
                artist = excluded.artist,
                album = excluded.album,
                track_title = excluded.track_title,
                user_rating = MAX(COALESCE(user_plex_ratings.user_rating, 0.0), COALESCE(excluded.user_rating, 0.0)),
                view_count = MAX(COALESCE(user_plex_ratings.view_count, 0), COALESCE(excluded.view_count, 0)),
                last_viewed_at = COALESCE(excluded.last_viewed_at, user_plex_ratings.last_viewed_at),
                updated_at = excluded.updated_at;
            """,
            rows,
        )
        conn.commit()
    return (len(rows), matched_cnt)


def _apply_plex_aggregates_to_tracks(conn: sqlite3.Connection) -> None:
    """Recalcula tracks.user_rating, plex_view_count y plex_last_viewed_at desde user_plex_ratings."""
    conn.execute("UPDATE tracks SET user_rating = 0.0, plex_view_count = 0, plex_last_viewed_at = NULL;")
    agg_rows = conn.execute(
        """
        SELECT
            track_id,
            ROUND(MAX(COALESCE(user_rating, 0.0)), 2) AS max_rating,
            MAX(COALESCE(view_count, 0)) AS max_views,
            MAX(last_viewed_at) AS max_viewed_at
        FROM user_plex_ratings
        WHERE track_id IS NOT NULL
        GROUP BY track_id;
        """
    ).fetchall()
    if agg_rows:
        conn.executemany(
            """
            UPDATE tracks
            SET user_rating = ?,
                plex_view_count = ?,
                plex_last_viewed_at = ?
            WHERE id = ?;
            """,
            [
                (
                    float(r["max_rating"] or 0.0),
                    int(r["max_views"] or 0),
                    r["max_viewed_at"],
                    int(r["track_id"]),
                )
                for r in agg_rows
            ],
        )


def replace_plex_ratings_snapshot(
    items: List[Dict[str, Any]],
    db_path: Path = DB_PATH,
    allow_empty_wipe: bool = False,
) -> Dict[str, Any]:
    """
    Reemplaza atómicamente el snapshot de valoraciones de Plex en user_plex_ratings y
    recalcula las columnas en tracks (reflejando también estrellas eliminadas en Plex).
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    rows = []
    matched_by_path = 0
    matched_by_metadata = 0
    for it in items:
        tid = it.get("track_id")
        method = str(it.get("match_method") or "")
        if tid is not None:
            if method.startswith("path"):
                matched_by_path += 1
            elif method.startswith("metadata"):
                matched_by_metadata += 1
        f_path = str(it.get("file_path") or "").strip()
        p_norm = normalize_plex_path(f_path)["canonical"]
        rows.append(
            (
                tid,
                str(it.get("plex_key") or ""),
                f_path,
                p_norm,
                str(it.get("artist") or "").strip(),
                str(it.get("album") or "").strip(),
                str(it.get("track_title") or "").strip(),
                round(max(0.0, min(5.0, float(it.get("user_rating") or 0.0))), 2),
                max(0, int(it.get("view_count") or 0)),
                it.get("last_viewed_at") or None,
                now_iso,
            )
        )

    with get_db_connection(db_path) as conn:
        if not rows and not allow_empty_wipe:
            existing_cnt = int(conn.execute("SELECT COUNT(*) FROM user_plex_ratings;").fetchone()[0] or 0)
            if existing_cnt > 0:
                raise RuntimeError(
                    "Plex devolvió 0 pistas; se cancela el borrado para proteger tus valoraciones locales."
                )
        conn.execute("DELETE FROM user_plex_ratings;")
        if rows:
            conn.executemany(
                """
                INSERT INTO user_plex_ratings (
                    track_id, plex_key, file_path, file_path_norm,
                    artist, album, track_title,
                    user_rating, view_count, last_viewed_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(plex_key) DO UPDATE SET
                    track_id = COALESCE(excluded.track_id, user_plex_ratings.track_id),
                    file_path = CASE WHEN excluded.file_path != '' THEN excluded.file_path ELSE user_plex_ratings.file_path END,
                    file_path_norm = CASE WHEN excluded.file_path_norm != '' THEN excluded.file_path_norm ELSE user_plex_ratings.file_path_norm END,
                    artist = excluded.artist,
                    album = excluded.album,
                    track_title = excluded.track_title,
                    user_rating = MAX(COALESCE(user_plex_ratings.user_rating, 0.0), COALESCE(excluded.user_rating, 0.0)),
                    view_count = MAX(COALESCE(user_plex_ratings.view_count, 0), COALESCE(excluded.view_count, 0)),
                    last_viewed_at = COALESCE(excluded.last_viewed_at, user_plex_ratings.last_viewed_at),
                    updated_at = excluded.updated_at;
                """,
                rows,
            )
        _apply_plex_aggregates_to_tracks(conn)
        conn.commit()

    invalidate_lastfm_overlay_cache()
    summary = get_plex_summary(db_path)
    summary["matched_by_path"] = matched_by_path
    summary["matched_by_metadata"] = matched_by_metadata
    return summary


def recalculate_and_relink_plex_stats(
    relink_orphans: bool = True,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    """Re-vincula registros de user_plex_ratings contra tracks y recalcula estrellas en tracks."""
    relinked_count = 0
    matched_by_path = 0
    matched_by_metadata = 0

    matcher_index = build_local_plex_matcher_index(db_path) if relink_orphans else None

    with get_db_connection(db_path) as conn:
        if matcher_index is not None:
            rows = conn.execute(
                """
                SELECT id, track_id, file_path, artist, album, track_title
                FROM user_plex_ratings;
                """
            ).fetchall()
            updates: List[Tuple[int, int]] = []
            for r in rows:
                tid, method = match_plex_track_in_index(
                    str(r["file_path"] or ""),
                    str(r["artist"] or ""),
                    str(r["album"] or ""),
                    str(r["track_title"] or ""),
                    matcher_index,
                )
                if tid is not None:
                    if method.startswith("path"):
                        matched_by_path += 1
                    elif method.startswith("metadata"):
                        matched_by_metadata += 1
                    if r["track_id"] != tid:
                        updates.append((tid, int(r["id"])))
            if updates:
                conn.executemany(
                    "UPDATE user_plex_ratings SET track_id = ? WHERE id = ?;",
                    updates,
                )
                relinked_count = len(updates)

        _apply_plex_aggregates_to_tracks(conn)
        conn.commit()

    invalidate_lastfm_overlay_cache()
    summary = get_plex_summary(db_path)
    summary["relinked_count"] = relinked_count
    summary["matched_by_path"] = matched_by_path
    summary["matched_by_metadata"] = matched_by_metadata
    return summary


def get_plex_summary(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Devuelve estadísticas consolidadas de puntuaciones por estrellas importadas desde Plex."""
    global _PLEX_SUMMARY_CACHE, _PLEX_SUMMARY_CACHE_TIME, _PLEX_SUMMARY_CACHE_STAMP
    now = time.time()
    use_cache = (db_path == DB_PATH)
    cur_stamp = get_db_file_stamp(db_path) if use_cache else None
    if use_cache and _PLEX_SUMMARY_CACHE is not None:
        if (now - _PLEX_SUMMARY_CACHE_TIME) < 2.5:
            return _PLEX_SUMMARY_CACHE.copy()
        if cur_stamp == _PLEX_SUMMARY_CACHE_STAMP and (now - _PLEX_SUMMARY_CACHE_TIME) < 60.0:
            return _PLEX_SUMMARY_CACHE.copy()

    try:
        with get_db_connection(db_path) as conn:
            pr_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_plex_items,
                    COALESCE(SUM(CASE WHEN track_id IS NOT NULL THEN 1 ELSE 0 END), 0) AS matched_plex_items,
                    COALESCE(SUM(CASE WHEN COALESCE(user_rating, 0.0) > 0 THEN 1 ELSE 0 END), 0) AS rated_plex_items
                FROM user_plex_ratings;
                """
            ).fetchone()
            tr_row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN COALESCE(user_rating, 0.0) > 0 THEN 1 ELSE 0 END), 0) AS rated_tracks_local,
                    COALESCE(SUM(CASE WHEN COALESCE(user_rating, 0.0) >= 4.9 THEN 1 ELSE 0 END), 0) AS stars_5_count,
                    COALESCE(SUM(CASE WHEN COALESCE(user_rating, 0.0) >= 4.0 THEN 1 ELSE 0 END), 0) AS stars_4plus_count,
                    COALESCE(AVG(CASE WHEN COALESCE(user_rating, 0.0) > 0 THEN user_rating ELSE NULL END), 0.0) AS avg_rating
                FROM tracks
                WHERE status = 'COMPLETED';
                """
            ).fetchone()
            sync_row = conn.execute(
                "SELECT value FROM app_settings WHERE key = 'plex_last_sync_at';"
            ).fetchone()
            mode_row = conn.execute(
                "SELECT value FROM app_settings WHERE key = 'plex_source_mode';"
            ).fetchone()

        total_plex = int(pr_row["total_plex_items"] or 0) if pr_row else 0
        matched_plex = int(pr_row["matched_plex_items"] or 0) if pr_row else 0
        rated_plex = int(pr_row["rated_plex_items"] or 0) if pr_row else 0
        res = {
            "total_plex_items": total_plex,
            "matched_plex_items": matched_plex,
            "unmatched_plex_items": max(0, total_plex - matched_plex),
            "rated_plex_items": rated_plex,
            "rated_tracks_local": int(tr_row["rated_tracks_local"] or 0) if tr_row else 0,
            "stars_5_count": int(tr_row["stars_5_count"] or 0) if tr_row else 0,
            "stars_4plus_count": int(tr_row["stars_4plus_count"] or 0) if tr_row else 0,
            "avg_rating": round(float(tr_row["avg_rating"] or 0.0), 2) if tr_row else 0.0,
            "last_sync_at": str(sync_row[0]) if sync_row and sync_row[0] else None,
            "source_mode": str(mode_row[0]) if mode_row and mode_row[0] in ("api", "sqlite") else "api",
        }
        if use_cache:
            _PLEX_SUMMARY_CACHE = res
            _PLEX_SUMMARY_CACHE_TIME = now
            _PLEX_SUMMARY_CACHE_STAMP = cur_stamp
        return res.copy()
    except sqlite3.OperationalError:
        return {
            "total_plex_items": 0,
            "matched_plex_items": 0,
            "unmatched_plex_items": 0,
            "rated_plex_items": 0,
            "rated_tracks_local": 0,
            "stars_5_count": 0,
            "stars_4plus_count": 0,
            "avg_rating": 0.0,
            "last_sync_at": None,
            "source_mode": "api",
        }


def get_track_plex_info(track_id: int, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    """Obtiene los datos de pista local y sus claves vinculadas en user_plex_ratings."""
    with get_db_connection(db_path) as conn:
        tr_row = conn.execute(
            """
            SELECT id, file_path, title, artist, album, COALESCE(user_rating, 0.0) AS user_rating
            FROM tracks
            WHERE id = ?;
            """,
            (int(track_id),),
        ).fetchone()
        if not tr_row:
            return None
        plex_rows = conn.execute(
            """
            SELECT id, plex_key, file_path, user_rating
            FROM user_plex_ratings
            WHERE track_id = ?
            ORDER BY id ASC;
            """,
            (int(track_id),),
        ).fetchall()
        return {
            "id": int(tr_row["id"]),
            "file_path": str(tr_row["file_path"] or ""),
            "title": str(tr_row["title"] or ""),
            "artist": str(tr_row["artist"] or ""),
            "album": str(tr_row["album"] or ""),
            "user_rating": round(float(tr_row["user_rating"] or 0.0), 2),
            "plex_entries": [dict(r) for r in plex_rows],
        }


def update_track_user_rating(
    track_id: int,
    stars: float,
    plex_key: Optional[str] = None,
    file_path: str = "",
    artist: str = "",
    album: str = "",
    title: str = "",
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    """Actualiza user_rating (0.0..5.0★) en tracks y en user_plex_ratings sin invalidar cachés acústicas."""
    clean_stars = round(max(0.0, min(5.0, float(stars))), 1)
    now_iso = datetime.now(timezone.utc).isoformat()
    tid = int(track_id)

    def _write() -> None:
        with get_db_connection(db_path) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                cur = conn.execute(
                    "UPDATE tracks SET user_rating = ?, updated_at = ? WHERE id = ?;",
                    (clean_stars, now_iso, tid),
                )
                if cur.rowcount == 0:
                    raise KeyError(f"Pista con ID {tid} no encontrada.")

                conn.execute(
                    "UPDATE user_plex_ratings SET user_rating = ?, updated_at = ? WHERE track_id = ?;",
                    (clean_stars, now_iso, tid),
                )

                if plex_key:
                    f_path = str(file_path or "").strip()
                    p_norm = normalize_plex_path(f_path)["canonical"]
                    conn.execute(
                        """
                        INSERT INTO user_plex_ratings (
                            track_id, plex_key, file_path, file_path_norm,
                            artist, album, track_title,
                            user_rating, view_count, last_viewed_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?)
                        ON CONFLICT(plex_key) DO UPDATE SET
                            track_id = COALESCE(excluded.track_id, user_plex_ratings.track_id),
                            file_path = CASE WHEN excluded.file_path != '' THEN excluded.file_path ELSE user_plex_ratings.file_path END,
                            file_path_norm = CASE WHEN excluded.file_path_norm != '' THEN excluded.file_path_norm ELSE user_plex_ratings.file_path_norm END,
                            artist = CASE WHEN excluded.artist != '' THEN excluded.artist ELSE user_plex_ratings.artist END,
                            album = CASE WHEN excluded.album != '' THEN excluded.album ELSE user_plex_ratings.album END,
                            track_title = CASE WHEN excluded.track_title != '' THEN excluded.track_title ELSE user_plex_ratings.track_title END,
                            user_rating = excluded.user_rating,
                            updated_at = excluded.updated_at;
                        """,
                        (
                            tid,
                            str(plex_key),
                            f_path,
                            p_norm,
                            str(artist or "").strip(),
                            str(album or "").strip(),
                            str(title or "").strip(),
                            clean_stars,
                            now_iso,
                        ),
                    )
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    _run_db_write_with_retry(_write)

    invalidate_lastfm_overlay_cache()
    return {
        "track_id": tid,
        "user_rating": clean_stars,
        "updated_at": now_iso,
    }



from db.artwork_repo import (  # noqa: E402,F401
    clear_artwork_cache_table,
    fetch_track_file_path_by_id,
    fetch_tracks_for_artwork_precache,
    get_artwork_cache_db_summary,
    get_track_artwork_cache_entry,
    upsert_track_artwork_cache,
    upsert_track_artwork_cache_batch,
)
from db.taxonomy_repo import (  # noqa: E402,F401
    clear_genre_taxonomy,
    fetch_albums_for_genre_taxonomy,
    fetch_genre_taxonomy_overlay_map,
    get_genre_taxonomy_overlay_signature,
    get_genre_taxonomy_summary,
    save_album_genre_taxonomy_atomic,
)
from db.traza_repo import (  # noqa: E402,F401
    _clamp_unit,
    _derive_traza_mood_and_acoustics,
    _parse_iso_unix,
    _safe_float,
    apply_traza_track_ratings,
    export_tracks_features_for_traza,
    get_local_track_traza_id,
    get_traza_sync_summary,
    get_traza_track_id_map,
    save_traza_resolved_track_ids,
)
