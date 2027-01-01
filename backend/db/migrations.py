"""Control de versión de esquema SQLite mediante PRAGMA user_version (#64).

Mantiene compatibilidad 100% hacia atrás con consumidores externos read-only:
no renombra ni elimina tablas ni columnas existentes.
"""

from __future__ import annotations

import sqlite3

SCHEMA_USER_VERSION = 2


def get_schema_user_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("PRAGMA user_version;").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def set_schema_user_version(conn: sqlite3.Connection, version: int = SCHEMA_USER_VERSION) -> None:
    v = max(0, int(version))
    conn.execute(f"PRAGMA user_version = {v};")
