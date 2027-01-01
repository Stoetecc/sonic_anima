"""Servicio de notificaciones nativas de escritorio (Windows Toast / Tray) para Sonic Anima."""

import logging
import os
import subprocess
import threading

logger = logging.getLogger(__name__)


def send_windows_notification(title: str, message: str) -> None:
    """
    Envía una notificación emergente (Toast) nativa del sistema operativo Windows
    en un hilo independiente para no bloquear el flujo del servidor.
    """
    def _worker():
        try:
            clean_title = str(title or "").replace("\r", " ").replace("\n", " ")[:60]
            clean_msg = str(message or "").replace("\r", " ").replace("\n", " ")[:160]

            ps_script = r"""
            try {
                [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
                [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
                $escTitle = [System.Security.SecurityElement]::Escape([string]$env:SONIC_TOAST_TITLE)
                $escMsg = [System.Security.SecurityElement]::Escape([string]$env:SONIC_TOAST_MSG)
                $template = '<toast><visual><binding template="ToastGeneric"><text>' + $escTitle + '</text><text>' + $escMsg + '</text></binding></visual></toast>'
                $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
                $xml.LoadXml($template)
                $toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
                [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("Sonic Anima").Show($toast)
            } catch {}
            """
            env = os.environ.copy()
            env["SONIC_TOAST_TITLE"] = clean_title
            env["SONIC_TOAST_MSG"] = clean_msg
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                creationflags=creationflags,
                env=env,
                timeout=5,
                check=False,
            )
        except Exception as exc:
            logger.debug("No se pudo emitir la notificación de Windows: %s", exc)

    thread = threading.Thread(target=_worker, daemon=True, name="ToastNotifier")
    thread.start()
