using System;
using System.Diagnostics;
using System.IO;
using System.Net.Sockets;
using System.Threading;
using System.Windows.Forms;

namespace SonicAnima
{
    static class Program
    {
        private const string MutexName = "Local\\SonicAnima_SingleInstance_Mutex";

        private static bool IsPortOpen(string host, int port, int timeoutMs = 500)
        {
            try
            {
                using (var client = new TcpClient())
                {
                    var result = client.BeginConnect(host, port, null, null);
                    bool success = result.AsyncWaitHandle.WaitOne(timeoutMs);
                    if (!success) return false;
                    client.EndConnect(result);
                    return true;
                }
            }
            catch
            {
                return false;
            }
        }

        [STAThread]
        static void Main()
        {
            // Si el servidor ya está escuchando en el puerto 8000 (ej. iniciado en segundo plano):
            // Simplemente abrir el navegador y no duplicar procesos.
            if (IsPortOpen("127.0.0.1", 8000))
            {
                try
                {
                    Process.Start(new ProcessStartInfo("http://127.0.0.1:8000") { UseShellExecute = true });
                }
                catch { }
                return;
            }

            bool createdNew;
            using (Mutex mutex = new Mutex(true, MutexName, out createdNew))
            {
                if (!createdNew)
                {
                    // Ya está en ejecución: abrir simplemente el navegador y salir
                    try
                    {
                        Process.Start(new ProcessStartInfo("http://127.0.0.1:8000") { UseShellExecute = true });
                    }
                    catch { }
                    return;
                }

                string baseDir = AppDomain.CurrentDomain.BaseDirectory;
                string venvPythonw = Path.Combine(baseDir, "backend", ".venv", "Scripts", "pythonw.exe");
                string venvPython = Path.Combine(baseDir, "backend", ".venv", "Scripts", "python.exe");
                string trayScript = Path.Combine(baseDir, "backend", "tray_service.py");

                string targetPython = null;
                if (File.Exists(venvPythonw))
                {
                    targetPython = venvPythonw;
                }
                else if (File.Exists(venvPython))
                {
                    targetPython = venvPython;
                }

                if (targetPython == null || !File.Exists(trayScript))
                {
                    MessageBox.Show(
                        "No se encontró el entorno virtual Python en 'backend\\.venv'.\n" +
                        "Por favor asegúrate de que el entorno esté creado o ejecuta start_app.bat primero para instalarlo.",
                        "Sonic Anima - Error de inicio",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return;
                }

                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = targetPython;
                psi.Arguments = "\"" + trayScript + "\"";
                psi.WorkingDirectory = Path.Combine(baseDir, "backend");
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.WindowStyle = ProcessWindowStyle.Hidden;

                try
                {
                    Process proc = Process.Start(psi);
                    if (proc != null)
                    {
                        // Esperar a que el proceso del servicio en la bandeja se cierre al pulsar "Salir"
                        proc.WaitForExit();
                    }
                }
                catch (Exception ex)
                {
                    MessageBox.Show(
                        "Error al iniciar el servicio de Sonic Anima:\n" + ex.Message,
                        "Sonic Anima",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                }
            }
        }
    }
}
