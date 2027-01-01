"""Supervisor y Gestor de Ciclo de Vida del Proceso Worker Independiente.

Ejecuta dentro del Servidor Web (Proceso A):
1. Inicia y monitoriza el proceso hijo compute_worker.py.
2. Despacha comandos a través de SQLite IPC y espera un ACK rápido para responder a la UI.
3. Permite Hard-Stop y Respawn instantáneo cuando se cancela o si el proceso worker crashea.
4. Auto-limpieza en atexit para garantizar cero procesos huérfanos.
"""

import atexit
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("sonic_anima.supervisor")

from config import BACKEND_DIR
from services.ipc_manager import (
    enqueue_command,
    get_command_status,
    init_ipc_db,
    prune_old_ipc_records,
    publish_telemetry,
    read_telemetry,
)


class WorkerProcessSupervisor:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.process: Optional[subprocess.Popen] = None
        self.worker_pid: Optional[int] = None
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_requested = False
        self.auto_respawn = True
        atexit.register(self.shutdown)

    def start_worker(self) -> bool:
        """Inicia el proceso compute_worker.py en un intérprete Python independiente."""
        with self._lock:
            if self.is_worker_alive():
                return True

            init_ipc_db()
            prune_old_ipc_records(keep_hours=6.0)
            python_exe = BACKEND_DIR / ".venv" / "Scripts" / "python.exe"
            if not python_exe.exists():
                python_exe = Path(sys.executable)

            worker_script = BACKEND_DIR / "compute_worker.py"
            my_pid = os.getpid()

            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"

            # Abrir archivo de log para el worker (con rotación si supera 10 MB)
            worker_log_path = BACKEND_DIR / "worker.log"
            try:
                if worker_log_path.exists() and worker_log_path.stat().st_size > 10 * 1024 * 1024:
                    old_wlog = worker_log_path.with_suffix(".log.old")
                    if old_wlog.exists():
                        try:
                            old_wlog.unlink()
                        except Exception:
                            pass
                    worker_log_path.rename(old_wlog)
            except Exception:
                pass

            try:
                log_fp = open(worker_log_path, "a", encoding="utf-8")
                log_fp.write(f"\n=======================================================\n")
                log_fp.write(f"Iniciando Compute Worker [{time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
                log_fp.write(f"Parent PID: {my_pid}\n")
                log_fp.write(f"=======================================================\n")
                log_fp.flush()
            except Exception:
                log_fp = subprocess.DEVNULL

            try:
                self.process = subprocess.Popen(
                    [str(python_exe), str(worker_script), "--parent-pid", str(my_pid)],
                    cwd=str(BACKEND_DIR),
                    stdout=log_fp,
                    stderr=log_fp,
                    stdin=subprocess.DEVNULL,
                    creationflags=creationflags,
                    env=env,
                )
                self.worker_pid = self.process.pid
                self._stop_requested = False
                logger.info(f"Compute Worker iniciado con PID={self.worker_pid}")

                if not self._monitor_thread or not self._monitor_thread.is_alive():
                    self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True, name="WorkerMonitor")
                    self._monitor_thread.start()

                # Esperar hasta 2.5s a que publique el primer heartbeat
                for _ in range(25):
                    time.sleep(0.1)
                    hb = read_telemetry("worker_heartbeat", max_age_sec=3.0)
                    if hb and hb.get("pid") == self.worker_pid:
                        logger.info("Heartbeat confirmado del Compute Worker.")
                        break

                return True
            except Exception as exc:
                logger.error(f"Error al iniciar compute_worker.py: {exc}", exc_info=True)
                return False
            finally:
                if log_fp is not subprocess.DEVNULL:
                    try:
                        log_fp.close()
                    except Exception:
                        pass

    def is_worker_alive(self) -> bool:
        """Verifica si el proceso worker sigue vivo."""
        with self._lock:
            if self.process is None:
                return False
            ret = self.process.poll()
            return ret is None

    def _monitor_loop(self) -> None:
        """Supervisa el proceso worker y lo reinicia si cae inesperadamente."""
        while not self._stop_requested:
            time.sleep(2.0)
            with self._lock:
                if self.process and not self._stop_requested:
                    ret = self.process.poll()
                    if ret is not None:
                        logger.warning(f"Compute Worker (PID={self.worker_pid}) terminó con código {ret}.")
                        self.process = None
                        self.worker_pid = None
                        if self.auto_respawn and not self._stop_requested:
                            logger.info("Reiniciando Compute Worker automáticamente tras salida inesperada...")
                            time.sleep(1.0)
                            self.start_worker()

    def dispatch_command_and_wait(
        self,
        command: str,
        params: Optional[Dict[str, Any]] = None,
        timeout_sec: float = 3.5,
    ) -> Optional[Dict[str, Any]]:
        """
        Encola un comando y espera unos milisegundos a que sea confirmado por el worker.
        Permite devolver el estado inmediatamente a FastAPI sin bloquear el bucle HTTP.
        """
        if not self.is_worker_alive():
            logger.warning("Worker no está vivo. Levantando worker antes de despachar comando...")
            self.start_worker()

        cmd_id = enqueue_command(command, params)
        start_t = time.perf_counter()

        while (time.perf_counter() - start_t) < timeout_sec:
            st = get_command_status(cmd_id)
            if st:
                if st["status"] == "COMPLETED":
                    return st.get("result")
                elif st["status"] == "FAILED":
                    err_msg = str(st.get("error_message") or f"Comando {command} falló en el worker.")
                    res_meta = st.get("result") or {}
                    if (isinstance(res_meta, dict) and res_meta.get("_error_type") == "ValueError") or err_msg.startswith("ValueError: "):
                        clean_msg = err_msg[len("ValueError: "):] if err_msg.startswith("ValueError: ") else err_msg
                        raise ValueError(clean_msg)
                    raise RuntimeError(err_msg)
            time.sleep(0.04)

        return None

    def force_kill_and_respawn(self) -> bool:
        """
        Hard-kill inmediato del proceso worker y todo su árbol de procesos.
        Libera instantáneamente la CPU/GPU y levanta un worker limpio en reposo.
        """
        with self._lock:
            logger.warning("Solicitado hard-kill inmediato del Compute Worker...")
            if self.process and self.process.poll() is None:
                pid = self.process.pid
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(pid)],
                        creationflags=creationflags,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                except Exception:
                    try:
                        self.process.kill()
                    except Exception:
                        pass

            self.process = None
            self.worker_pid = None

            # Actualizar telemetría para reflejar estado IDLE tras la muerte
            now = time.time()
            publish_telemetry("pipeline", {"state": "IDLE", "current_phase_id": "idle", "overall_progress_pct": 0.0, "elapsed_seconds": 0.0})
            publish_telemetry("analysis", {"state": "IDLE", "current_file": None, "tracks_per_sec": 0.0})
            publish_telemetry("precompute", {"is_active": False, "status": "IDLE"})
            publish_telemetry("constellations_sweep", {"is_active": False, "status": "IDLE"})
            publish_telemetry("lyrics_capture", {"is_running": False, "is_paused": False, "phase": "idle"})
            publish_telemetry("lyrics_llm", {"is_running": False, "is_paused": False, "phase": "idle"})
            publish_telemetry("album_lyrics_llm", {"is_running": False, "is_paused": False, "phase": "idle"})

            time.sleep(0.5)
            logger.info("Levantando nuevo Compute Worker limpio...")
            return self.start_worker()

    def shutdown(self) -> None:
        """Detiene limpiamente el proceso worker (intenta worker.stop antes de taskkill)."""
        self._stop_requested = True
        self.auto_respawn = False
        with self._lock:
            if self.process and self.process.poll() is None:
                pid = self.process.pid
                try:
                    enqueue_command("worker.stop", {})
                except Exception:
                    pass
                deadline = time.perf_counter() + 2.0
                while time.perf_counter() < deadline:
                    if self.process.poll() is not None:
                        break
                    time.sleep(0.1)
                if self.process.poll() is None:
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    try:
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(pid)],
                            creationflags=creationflags,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                        )
                    except Exception:
                        try:
                            self.process.kill()
                        except Exception:
                            pass
            self.process = None
            self.worker_pid = None


# Instancia singleton del supervisor en el proceso servidor web
worker_supervisor = WorkerProcessSupervisor()
