"""Gestor IPC ultra-ligero y atómico sobre SQLite WAL para comunicación entre procesos.

Utiliza una base de datos SQLite independiente (ipc_bus.db) de solo unos pocos kilobytes,
aislando completamente la comunicación entre procesos de la base de datos principal de música
(music_library.db) para evitar contención de bloqueos y saturación de disco I/O.
"""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

from config import IPC_DB_PATH


@contextmanager
def get_ipc_connection(db_path: Path = IPC_DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    """Proporciona una conexión ultraligera a la base de datos IPC."""
    conn = sqlite3.connect(str(db_path), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        yield conn
    finally:
        conn.close()


def init_ipc_db(db_path: Path = IPC_DB_PATH) -> None:
    """Crea las tablas IPC si no existen en su propia base de datos dedicada."""
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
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
                status TEXT NOT NULL DEFAULT 'PENDING', -- PENDING, PROCESSING, COMPLETED, FAILED
                worker_pid INTEGER DEFAULT 0,
                result_json TEXT DEFAULT NULL,
                error_message TEXT DEFAULT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ipc_commands_status ON ipc_commands(status);")
        conn.commit()
    finally:
        conn.close()


# =============================================================================
# TELEMETRÍA (Worker -> Web Server)
# =============================================================================

_LAST_TELEMETRY_PAYLOADS: Dict[str, str] = {}
_LAST_HEARTBEAT_WRITE_TIME: float = 0.0


def publish_telemetry(channel: str, data: Dict[str, Any], worker_pid: int = 0) -> None:
    """Publica una instantánea atómica de telemetría pre-serializada."""
    now = time.time()
    payload = json.dumps(data, ensure_ascii=False)
    with get_ipc_connection() as conn:
        conn.execute(
            """
            INSERT INTO ipc_telemetry (channel, payload_json, worker_pid, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(channel) DO UPDATE SET
                payload_json = excluded.payload_json,
                worker_pid = excluded.worker_pid,
                updated_at = excluded.updated_at;
            """,
            (channel, payload, worker_pid, now),
        )
        conn.commit()
    _LAST_TELEMETRY_PAYLOADS[channel] = payload


def publish_telemetry_batch(
    channels_data: Dict[str, Dict[str, Any]],
    worker_pid: int = 0,
    force: bool = False,
) -> None:
    """Publica múltiples canales de telemetría. Evita escrituras a disco si los datos no han cambiado."""
    global _LAST_HEARTBEAT_WRITE_TIME
    now = time.time()
    rows = []

    for ch, data in channels_data.items():
        payload = json.dumps(data, ensure_ascii=False)
        last_payload = _LAST_TELEMETRY_PAYLOADS.get(ch)

        if ch == "worker_heartbeat":
            # Actualizar latido periódicamente (al menos cada 2s) o si se fuerza
            if force or (now - _LAST_HEARTBEAT_WRITE_TIME) >= 2.0 or last_payload != payload:
                rows.append((ch, payload, worker_pid, now))
                _LAST_TELEMETRY_PAYLOADS[ch] = payload
                _LAST_HEARTBEAT_WRITE_TIME = now
        else:
            if force or last_payload != payload:
                rows.append((ch, payload, worker_pid, now))
                _LAST_TELEMETRY_PAYLOADS[ch] = payload

    if not rows:
        return

    with get_ipc_connection() as conn:
        conn.executemany(
            """
            INSERT INTO ipc_telemetry (channel, payload_json, worker_pid, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(channel) DO UPDATE SET
                payload_json = excluded.payload_json,
                worker_pid = excluded.worker_pid,
                updated_at = excluded.updated_at;
            """,
            rows,
        )
        conn.commit()


def read_telemetry(channel: str, max_age_sec: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """
    Lee el último snapshot de telemetría publicado en un canal.
    Si el proceso está en estado RUNNING y han pasado unos segundos desde el último snapshot
    (por cálculo intensivo en C/Numba), interpola suavemente elapsed_seconds para que el reloj no se congele.
    """
    try:
        with get_ipc_connection() as conn:
            row = conn.execute(
                "SELECT payload_json, worker_pid, updated_at FROM ipc_telemetry WHERE channel = ?;",
                (channel,),
            ).fetchone()
            if not row:
                return None
            payload_str, worker_pid, updated_at = row[0], row[1], row[2]
            age = max(0.0, time.time() - updated_at)
            if max_age_sec is not None and age > max_age_sec:
                return None
            try:
                data = json.loads(payload_str)
                if isinstance(data, dict):
                    if age > 0.5 and age < 120.0:
                        st = data.get("state") or data.get("status")
                        if st == "RUNNING" and "elapsed_seconds" in data and isinstance(data["elapsed_seconds"], (int, float)):
                            data["elapsed_seconds"] = round(float(data["elapsed_seconds"]) + age, 1)
                    data["_ipc_meta"] = {
                        "worker_pid": worker_pid,
                        "updated_at": updated_at,
                        "age_sec": round(age, 2),
                    }
                return data
            except Exception:
                return None
    except Exception:
        return None


def get_all_telemetry_channels() -> Dict[str, Dict[str, Any]]:
    """Devuelve un mapa con el estado de todos los canales activos."""
    try:
        with get_ipc_connection() as conn:
            rows = conn.execute("SELECT channel, payload_json, worker_pid, updated_at FROM ipc_telemetry;").fetchall()
            result = {}
            for r in rows:
                try:
                    ch, payload, pid, upd = r[0], json.loads(r[1]), r[2], r[3]
                    payload["_ipc_meta"] = {
                        "worker_pid": pid,
                        "updated_at": upd,
                        "age_sec": round(time.time() - upd, 2),
                    }
                    result[ch] = payload
                except Exception:
                    pass
            return result
    except Exception:
        return {}


# =============================================================================
# COLA DE COMANDOS (Web Server -> Worker)
# =============================================================================

def enqueue_command(command: str, params: Optional[Dict[str, Any]] = None) -> int:
    """Encola un comando para que sea consumido por el proceso Worker."""
    now = time.time()
    params_str = json.dumps(params or {}, ensure_ascii=False)
    with get_ipc_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO ipc_commands (command, params_json, status, created_at, updated_at)
            VALUES (?, ?, 'PENDING', ?, ?);
            """,
            (command, params_str, now, now),
        )
        conn.commit()
        return cursor.lastrowid


def fetch_pending_commands(worker_pid: int, limit: int = 5) -> List[Dict[str, Any]]:
    """Obtiene los siguientes comandos pendientes y los marca como PROCESSING de forma atómica."""
    now = time.time()
    try:
        conn = sqlite3.connect(str(IPC_DB_PATH), timeout=10.0, check_same_thread=False, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA temp_store=MEMORY;")
            conn.execute("BEGIN IMMEDIATE;")
            rows = conn.execute(
                """
                SELECT id, command, params_json
                FROM ipc_commands
                WHERE status = 'PENDING'
                ORDER BY id ASC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
            if not rows:
                conn.execute("COMMIT;")
                return []

            ids = [r[0] for r in rows]
            placeholders = ",".join("?" for _ in ids)
            conn.execute(
                f"""
                UPDATE ipc_commands
                SET status = 'PROCESSING', worker_pid = ?, updated_at = ?
                WHERE id IN ({placeholders});
                """,
                [worker_pid, now] + ids,
            )
            conn.execute("COMMIT;")

            commands = []
            for r in rows:
                try:
                    p = json.loads(r[2])
                except Exception:
                    p = {}
                commands.append({
                    "id": r[0],
                    "command": r[1],
                    "params": p,
                })
            return commands
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except Exception:
                pass
            return []
        finally:
            conn.close()
    except Exception:
        return []


def mark_command_done(
    command_id: int,
    status: str = "COMPLETED",
    result: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    """Marca un comando como completado o fallido."""
    now = time.time()
    res_str = json.dumps(result or {}, ensure_ascii=False) if result else None
    try:
        with get_ipc_connection() as conn:
            conn.execute(
                """
                UPDATE ipc_commands
                SET status = ?, result_json = ?, error_message = ?, updated_at = ?
                WHERE id = ?;
                """,
                (status, res_str, error, now, command_id),
            )
            conn.commit()
    except Exception:
        pass


def get_command_status(command_id: int) -> Optional[Dict[str, Any]]:
    """Consulta el estado y resultado de un comando."""
    try:
        with get_ipc_connection() as conn:
            row = conn.execute(
                "SELECT id, command, status, result_json, error_message, created_at, updated_at FROM ipc_commands WHERE id = ?;",
                (command_id,),
            ).fetchone()
            if not row:
                return None
            res = None
            if row[3]:
                try:
                    res = json.loads(row[3])
                except Exception:
                    pass
            return {
                "id": row[0],
                "command": row[1],
                "status": row[2],
                "result": res,
                "error_message": row[4],
                "created_at": row[5],
                "updated_at": row[6],
            }
    except Exception:
        return None


def fail_stale_processing_commands(
    reason: str = "Worker reiniciado antes de completar el comando.",
    db_path: Path = IPC_DB_PATH,
) -> int:
    """Marca como FAILED los comandos que quedaron en PROCESSING tras un reinicio/hard-kill."""
    now = time.time()
    try:
        with get_ipc_connection(db_path) as conn:
            cur = conn.execute(
                """
                UPDATE ipc_commands
                SET status = 'FAILED', error_message = ?, updated_at = ?
                WHERE status = 'PROCESSING';
                """,
                (reason, now),
            )
            conn.commit()
            return int(cur.rowcount or 0)
    except Exception:
        return 0


def prune_old_ipc_records(keep_hours: float = 6.0, db_path: Path = IPC_DB_PATH) -> None:
    """Limpia registros antiguos de comandos (incluyendo huérfanos PENDING/PROCESSING > 1h)."""
    now = time.time()
    cutoff = now - (keep_hours * 3600.0)
    orphan_cutoff = now - 3600.0
    try:
        with get_ipc_connection(db_path) as conn:
            conn.execute(
                "DELETE FROM ipc_commands WHERE updated_at < ? AND status IN ('COMPLETED', 'FAILED');",
                (cutoff,),
            )
            conn.execute(
                "DELETE FROM ipc_commands WHERE updated_at < ? AND status IN ('PENDING', 'PROCESSING');",
                (orphan_cutoff,),
            )
            conn.commit()
    except Exception:
        pass
