"""Servicio en segundo plano con icono en la bandeja del sistema (System Tray) para Sonic Anima.

Permite ejecutar el servidor backend FastAPI (sirviendo tanto la API como la interfaz web compilada)
de manera silenciosa sin terminales de consola, accesible desde cualquier dispositivo de la red local.
"""

import atexit
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from typing import Optional

from PIL import Image
import pystray
from pystray import Menu, MenuItem

from config import PUBLIC_URL


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
LOG_FILE = BASE_DIR / "backend.log"
ICON_PNG = BASE_DIR / "sonic_anima_icon.png"
ICON_ICO = BASE_DIR / "sonic_anima_icon.ico"
PORT = 8000
HTTPS_URL = PUBLIC_URL
TRAY_MUTEX_NAME = "Local\\SonicAnima_TrayApp_Mutex"
_tray_mutex_handle = None


def check_single_tray_instance() -> bool:
    """Garantiza que solo una instancia de la aplicación de bandeja esté activa simultáneamente."""
    global _tray_mutex_handle
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        _tray_mutex_handle = kernel32.CreateMutexW(None, False, TRAY_MUTEX_NAME)
        # 183 = ERROR_ALREADY_EXISTS
        if kernel32.GetLastError() == 183:
            return False
        return True
    except Exception:
        return True

STARTUP_DIR = Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
SHORTCUT_PATH = STARTUP_DIR / "SonicAnima.lnk"
LEGACY_SHORTCUT_PATH = STARTUP_DIR / "MusicGalaxyStudio.lnk"
EXE_PATH = PROJECT_ROOT / "SonicAnima.exe"


def get_local_ip() -> str:
    """Obtiene la dirección IP local del equipo en la red (WiFi/Ethernet)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        # No envía paquetes reales; determina la interfaz de salida hacia la LAN
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def copy_to_clipboard(text: str) -> None:
    """Copia texto al portapapeles de Windows de forma silenciosa e instantánea."""
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run(
            ["clip"],
            input=text.encode("utf-16"),
            creationflags=creationflags,
            check=False,
        )
    except Exception:
        pass


def is_autostart_enabled() -> bool:
    """Verifica si el acceso directo de inicio automático con Windows existe."""
    return SHORTCUT_PATH.exists()


def set_autostart(enable: bool) -> None:
    """Crea o elimina el acceso directo en la carpeta de inicio de Windows."""
    try:
        if LEGACY_SHORTCUT_PATH.exists():
            LEGACY_SHORTCUT_PATH.unlink()
        if enable:
            target = str(EXE_PATH if EXE_PATH.exists() else (BASE_DIR / ".venv" / "Scripts" / "pythonw.exe"))
            args = "" if EXE_PATH.exists() else f'"{BASE_DIR / "tray_service.py"}"'
            work_dir = str(PROJECT_ROOT)
            ico = str(ICON_ICO if ICON_ICO.exists() else "")

            ps_cmd = (
                f"$ws = New-Object -ComObject WScript.Shell; "
                f"$sc = $ws.CreateShortcut('{SHORTCUT_PATH}'); "
                f"$sc.TargetPath = '{target}'; "
                f"$sc.Arguments = '{args}'; "
                f"$sc.WorkingDirectory = '{work_dir}'; "
                + (f"$sc.IconLocation = '{ico}'; " if ico else "")
                + "$sc.Save()"
            )
            subprocess.run(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_cmd],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
        else:
            if SHORTCUT_PATH.exists():
                SHORTCUT_PATH.unlink()
    except Exception as exc:
        print(f"[TrayService] Error al modificar autostart: {exc}", file=sys.stderr)


def rotate_log_if_needed(log_path: Path, max_bytes: int = 10 * 1024 * 1024) -> None:
    """Rota archivos de log si superan el tamaño máximo para evitar consumo excesivo de disco."""
    try:
        if log_path.exists() and log_path.stat().st_size > max_bytes:
            old_log = log_path.with_suffix(".log.old")
            if old_log.exists():
                try:
                    old_log.unlink()
                except Exception:
                    pass
            log_path.rename(old_log)
    except Exception:
        pass


class BackendManager:
    """Administra el proceso hijo de FastAPI en segundo plano sin consola."""

    AUTO_RESTART_MAX_ATTEMPTS = 5
    AUTO_RESTART_WINDOW_SEC = 300.0

    def __init__(self) -> None:
        self.process: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self.is_running = False
        self.on_crash_callback = None
        self.on_restart_callback = None
        self._watchdog_thread: Optional[threading.Thread] = None
        self._stop_requested = False
        self._crash_timestamps: list[float] = []

    def _append_log(self, msg: str) -> None:
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as fp:
                fp.write(f"\n{msg}\n")
        except Exception:
            pass

    def _watchdog_loop(self) -> None:
        while not self._stop_requested:
            time.sleep(1.5)
            crashed_code: Optional[int] = None
            with self._lock:
                if self.process and self.is_running and not self._stop_requested:
                    ret = self.process.poll()
                    if ret is not None and not self._stop_requested:
                        self.is_running = False
                        crashed_code = ret

            if crashed_code is None:
                continue

            msg = f"[TrayService] CRITICAL: El proceso backend (main.py) terminó inesperadamente con código de salida {crashed_code}."
            print(msg, file=sys.stderr)
            self._append_log(msg)

            if self.on_crash_callback:
                try:
                    self.on_crash_callback(crashed_code)
                except Exception:
                    pass

            now = time.monotonic()
            self._crash_timestamps = [
                ts for ts in self._crash_timestamps
                if (now - ts) <= self.AUTO_RESTART_WINDOW_SEC
            ]
            self._crash_timestamps.append(now)
            attempt = len(self._crash_timestamps)

            if attempt > self.AUTO_RESTART_MAX_ATTEMPTS:
                limit_msg = (
                    f"[TrayService] CRITICAL: Demasiados crashes consecutivos ({attempt} en "
                    f"{int(self.AUTO_RESTART_WINDOW_SEC)}s). Auto-reinicio pausado hasta intervención manual."
                )
                print(limit_msg, file=sys.stderr)
                self._append_log(limit_msg)
                continue

            delay = min(30.0, 3.0 * (2 ** (attempt - 1)))
            retry_msg = (
                f"[TrayService] Auto-reiniciando backend en {delay:.0f}s "
                f"(intento {attempt}/{self.AUTO_RESTART_MAX_ATTEMPTS})..."
            )
            print(retry_msg, file=sys.stderr)
            self._append_log(retry_msg)

            deadline = time.monotonic() + delay
            while time.monotonic() < deadline and not self._stop_requested:
                time.sleep(0.5)

            if self._stop_requested:
                break

            if self.start():
                ok_msg = f"[TrayService] Backend auto-reiniciado correctamente (intento {attempt})."
                print(ok_msg, file=sys.stderr)
                self._append_log(ok_msg)
                if self.on_restart_callback:
                    try:
                        self.on_restart_callback(attempt)
                    except Exception:
                        pass

    def is_backend_healthy(self, timeout: float = 0.6) -> bool:
        """Comprueba si el servidor FastAPI ya se encuentra respondiendo satisfactoriamente."""
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/health")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def start(self) -> bool:
        with self._lock:
            if self.process and self.process.poll() is None:
                return True

            # Si ya hay un servidor activo en el puerto 8000 (ej. iniciado por terminal o previo),
            # no intentar spawnear otro proceso main.py que crashearía por colisión de socket (Errno 10048).
            if self.is_backend_healthy():
                self.is_running = True
                self._stop_requested = False
                return True

            python_exe = BASE_DIR / ".venv" / "Scripts" / "python.exe"
            if not python_exe.exists():
                python_exe = Path(sys.executable)

            try:
                rotate_log_if_needed(LOG_FILE)
                log_fp = open(LOG_FILE, "a", encoding="utf-8")
                log_fp.write(f"\n====================================================================\n")
                log_fp.write(f"Iniciando Sonic Anima Server [{time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
                https_suffix = f" | HTTPS: {HTTPS_URL}" if HTTPS_URL else ""
                log_fp.write(f"Puerto: {PORT} (0.0.0.0) | Web LAN disponible en http://{get_local_ip()}:{PORT}{https_suffix}\n")
                log_fp.write(f"====================================================================\n")
                log_fp.flush()
            except Exception:
                log_fp = subprocess.DEVNULL

            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["SONIC_ANIMA_RELOAD"] = "false"
            if os.name == "nt":
                env.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

            try:
                self.process = subprocess.Popen(
                    [str(python_exe), "main.py"],
                    cwd=str(BASE_DIR),
                    stdout=log_fp,
                    stderr=log_fp,
                    stdin=subprocess.DEVNULL,
                    creationflags=creationflags,
                    env=env,
                )
                self.is_running = True
                self._stop_requested = False
                if not self._watchdog_thread or not self._watchdog_thread.is_alive():
                    self._watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
                    self._watchdog_thread.start()
                return True
            except Exception as exc:
                print(f"[TrayService] Error al iniciar backend: {exc}", file=sys.stderr)
                self.is_running = False
                return False
            finally:
                if log_fp is not subprocess.DEVNULL:
                    try:
                        log_fp.close()
                    except Exception:
                        pass

    def stop(self) -> None:
        self._stop_requested = True
        with self._lock:
            if self.process and self.process.poll() is None:
                pid = self.process.pid
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                # Terminar de forma exhaustiva el árbol del proceso en Windows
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
            self.is_running = False

    def restart(self) -> None:
        self._crash_timestamps.clear()
        self.stop()
        time.sleep(1.0)
        self.start()


class SonicAnimaTrayApp:
    def __init__(self) -> None:
        self.backend = BackendManager()
        self.backend.on_crash_callback = self._handle_backend_crash
        self.backend.on_restart_callback = self._handle_backend_autorestart
        self.local_ip = get_local_ip()
        self.icon: Optional[pystray.Icon] = None
        atexit.register(self.shutdown)

    def _handle_backend_crash(self, code: int) -> None:
        if self.icon:
            try:
                self.icon.title = f"⚠️ Sonic Anima · Reiniciando tras crash ({code})"
                if hasattr(self.icon, "notify"):
                    self.icon.notify(
                        f"El servidor backend se cerró inesperadamente (código {code}). Intentando auto-reinicio...",
                        "Sonic Anima - Error Crítico",
                    )
                if hasattr(self.icon, "update_menu"):
                    self.icon.update_menu()
            except Exception:
                pass

    def _handle_backend_autorestart(self, attempt: int) -> None:
        if self.icon:
            try:
                self.icon.title = "Sonic Anima · Servidor Activo"
                if hasattr(self.icon, "notify"):
                    self.icon.notify(
                        f"Servidor backend recuperado automáticamente (intento {attempt}).",
                        "Sonic Anima",
                    )
                if hasattr(self.icon, "update_menu"):
                    self.icon.update_menu()
            except Exception:
                pass

    def load_icon_image(self) -> Image.Image:
        if ICON_PNG.exists():
            try:
                return Image.open(ICON_PNG)
            except Exception:
                pass
        # Fallback si no existiera la imagen
        from PIL import ImageDraw
        img = Image.new("RGBA", (64, 64), (15, 12, 35, 255))
        d = ImageDraw.Draw(img)
        d.ellipse([10, 10, 54, 54], fill=(236, 72, 153, 255), outline=(59, 130, 246, 255))
        return img

    def on_open_browser(self, _icon=None, _item=None) -> None:
        webbrowser.open(f"http://127.0.0.1:{PORT}")

    def on_copy_https_url(self, _icon=None, _item=None) -> None:
        copy_to_clipboard(HTTPS_URL)
        if self.icon and hasattr(self.icon, "notify"):
            try:
                self.icon.notify(f"Enlace HTTPS (LAN/VPN) copiado:\n{HTTPS_URL}", "Sonic Anima")
            except Exception:
                pass

    def on_copy_lan_url(self, _icon=None, _item=None) -> None:
        url = f"http://{self.local_ip}:{PORT}"
        copy_to_clipboard(url)
        if self.icon and hasattr(self.icon, "notify"):
            try:
                self.icon.notify(f"Enlace para dispositivos en red copiado:\n{url}", "Sonic Anima")
            except Exception:
                pass

    def on_open_logs(self, _icon=None, _item=None) -> None:
        if not LOG_FILE.exists():
            LOG_FILE.write_text("Registro inicializado.\n", encoding="utf-8")
        try:
            os.startfile(str(LOG_FILE))
        except Exception:
            subprocess.Popen(["notepad.exe", str(LOG_FILE)])

    def on_open_folder(self, _icon=None, _item=None) -> None:
        try:
            os.startfile(str(PROJECT_ROOT))
        except Exception:
            pass

    def on_restart(self, _icon=None, _item=None) -> None:
        self.backend.restart()
        if self.icon and hasattr(self.icon, "notify"):
            try:
                self.icon.notify("Servidor backend reiniciado correctamente.", "Sonic Anima")
            except Exception:
                pass

    def on_toggle_autostart(self, icon, _item=None) -> None:
        current = is_autostart_enabled()
        set_autostart(not current)
        if icon and hasattr(icon, "update_menu"):
            icon.update_menu()

    def on_exit(self, icon, _item=None) -> None:
        self.shutdown()
        icon.stop()

    def shutdown(self) -> None:
        self.backend.stop()

    def build_menu(self) -> Menu:
        lan_label = f"📱 Copiar enlace LAN (http://{self.local_ip}:{PORT})"

        if self.backend.is_running:
            status_item = MenuItem("🎵 Sonic Anima (Activo)", None, enabled=False)
            restart_label = "🔄 Reiniciar servidor"
        else:
            status_item = MenuItem("⚠️ Servidor Detenido (Crash)", None, enabled=False)
            restart_label = "⚡ Iniciar / Reiniciar servidor ahora"

        menu_items = [
            status_item,
            MenuItem("🌐 Abrir en el navegador", self.on_open_browser, default=True),
        ]
        if HTTPS_URL:
            menu_items.append(MenuItem(f"🔒 Copiar enlace HTTPS ({HTTPS_URL})", self.on_copy_https_url))
        menu_items.extend([
            MenuItem(lan_label, self.on_copy_lan_url),
            Menu.SEPARATOR,
            MenuItem(restart_label, self.on_restart),
            MenuItem("📄 Ver registros (backend.log)", self.on_open_logs),
            MenuItem("📁 Abrir carpeta del proyecto", self.on_open_folder),
            Menu.SEPARATOR,
            MenuItem(
                "🚀 Iniciar con Windows",
                self.on_toggle_autostart,
                checked=lambda _item: is_autostart_enabled(),
            ),
            MenuItem("❌ Salir", self.on_exit),
        ])
        return Menu(*menu_items)

    def run(self) -> None:
        # 1. Iniciar backend en segundo plano sin consola
        self.backend.start()

        # 2. Esperar con sondeo activo a que el backend esté listo solo si se solicita apertura automática
        def wait_and_open():
            start = time.time()
            while time.time() - start < 35:
                try:
                    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/health")
                    with urllib.request.urlopen(req, timeout=0.8) as resp:
                        if resp.status == 200:
                            time.sleep(0.3)
                            self.on_open_browser()
                            return
                except Exception:
                    time.sleep(0.35)
            # Fallback si superó el tiempo máximo
            self.on_open_browser()

        should_open_browser = (
            "--open-browser" in sys.argv
            or os.environ.get("SONIC_ANIMA_OPEN_BROWSER") == "1"
        ) and (
            "--no-browser" not in sys.argv
            and os.environ.get("SONIC_ANIMA_NO_BROWSER") != "1"
        )
        if should_open_browser:
            threading.Thread(target=wait_and_open, daemon=True).start()

        # 3. Iniciar icono en la bandeja del sistema (System Tray)
        img = self.load_icon_image()
        self.icon = pystray.Icon(
            name="SonicAnima",
            icon=img,
            title="Sonic Anima · Servidor Activo",
            menu=self.build_menu(),
        )
        self.icon.run()


if __name__ == "__main__":
    if not check_single_tray_instance():
        # Ya existe una instancia activa en la bandeja del sistema.
        # Abrir el navegador directamente para conveniencia del usuario y terminar limpiamente.
        if "--no-browser" not in sys.argv and os.environ.get("SONIC_ANIMA_NO_BROWSER") != "1":
            try:
                webbrowser.open(f"http://127.0.0.1:{PORT}")
            except Exception:
                pass
        sys.exit(0)

    app = SonicAnimaTrayApp()
    app.run()
