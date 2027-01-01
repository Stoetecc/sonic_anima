"""Script de alta velocidad para retroalimentar (backfill) embeddings MERT-v1-330M (1024D)
en todas las canciones completadas de la base de datos SQLite.

Optimizado para GPU CUDA:
- Carga de audio multihilo paralela (satura la lectura de disco local o red SMB).
- Inferencia agrupada (batching) en GPU CUDA con PyTorch FP16.
- Actualización atómica en SQLite por bloques con modo WAL.
- Reanudable: si se interrumpe con Ctrl+C, continúa exactamente donde se quedó.
"""

import os
import sys
import time
import json
import sqlite3
import argparse
import warnings
import subprocess
from pathlib import Path
from math import gcd
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple, Optional, Dict, Any

# Suprimir avisos molestos de librerías en consola
warnings.filterwarnings("ignore")

# Asegurar UTF-8 en Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# Configurar rutas y variables de entorno
BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from config import (
    DB_PATH,
    MODEL_CACHE_DIR,
    MERT_MODEL_ID,
    MERT_SAMPLE_RATE,
    MERT_WINDOW_SEC,
    MERT_NUM_WINDOWS,
    MERT_EMBEDDING_DIM,
)
from database import get_db_connection, init_db

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly


def _has_large_id3_tag(file_path: str) -> bool:
    """Detecta rápidamente si un archivo MP3 tiene cabeceras ID3v2 > 60KB
    que harían fallar a libmpg123 en libsndfile con 'Giving up searching valid MPEG header'.
    """
    try:
        with open(file_path, "rb") as f:
            hdr = f.read(10)
            if len(hdr) == 10 and hdr[:3] == b"ID3":
                tag_size = (hdr[6] << 21) | (hdr[7] << 14) | (hdr[8] << 7) | hdr[9]
                return tag_size > 60000
    except Exception:
        pass
    return False


def _extract_windows_via_ffmpeg(file_path: str) -> Optional[List[np.ndarray]]:
    """Extrae 4 ventanas de 10s a 24 kHz usando FFmpeg nativo (rápido, silencioso y sin límite de cabecera)."""
    try:
        target_len = int(round(MERT_WINDOW_SEC * MERT_SAMPLE_RATE))  # 240,000 samples
        cmd = [
            "ffmpeg",
            "-t", "60.0",
            "-i", file_path,
            "-ar", str(MERT_SAMPLE_RATE),
            "-ac", "1",
            "-f", "f32le",
            "-loglevel", "error",
            "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=15)
        if res.returncode != 0 or not res.stdout:
            return None

        y = np.frombuffer(res.stdout, dtype=np.float32)
        total_len = len(y)
        if total_len < int(MERT_SAMPLE_RATE * 5.0):
            return None

        chunks_24k = []
        if total_len >= target_len * 2:
            step = (total_len - target_len) // (MERT_NUM_WINDOWS - 1)
            for i in range(MERT_NUM_WINDOWS):
                st = min(i * step, total_len - target_len)
                chunks_24k.append(y[st : st + target_len])
        else:
            c = y[:target_len]
            if len(c) < target_len:
                c = np.pad(c, (0, target_len - len(c)))
            chunks_24k = [c] * MERT_NUM_WINDOWS

        return chunks_24k
    except Exception:
        return None


def extract_mert_windows_from_file(file_path: str) -> Optional[List[np.ndarray]]:
    """Extrae 4 fragmentos de 10s remuestreados a 24 kHz usando seeks directos (I/O ligero)."""
    if not os.path.exists(file_path):
        return None

    # Si es MP3 con tags ID3 pesados (ej. carátula HQ), SoundFile fallará: usamos FFmpeg directamente
    if file_path.lower().endswith(".mp3") and _has_large_id3_tag(file_path):
        return _extract_windows_via_ffmpeg(file_path)

    try:
        info = sf.info(file_path)
        sr = info.samplerate
        dur = info.duration
        if dur < 5.0 or info.frames < 1000:
            return None

        win_src = int(round(MERT_WINDOW_SEC * sr))
        target_len = int(round(MERT_WINDOW_SEC * MERT_SAMPLE_RATE))
        g = gcd(int(MERT_SAMPLE_RATE), int(sr))
        up = int(MERT_SAMPLE_RATE) // g
        down = int(sr) // g

        chunks_24k = []
        with sf.SoundFile(file_path, "r") as sfile:
            anchors = [0.15, 0.38, 0.62, 0.85]
            for ratio in anchors:
                center = int(round(dur * ratio * sr))
                st = max(0, min(center - win_src // 2, max(0, info.frames - win_src)))
                sfile.seek(st)
                raw = sfile.read(frames=win_src, dtype="float32", always_2d=True)

                if raw.shape[1] > 1:
                    mono = np.mean(raw, axis=1)
                else:
                    mono = raw[:, 0]

                if len(mono) < win_src:
                    mono = np.pad(mono, (0, win_src - len(mono)))

                if up == down:
                    resampled = mono
                else:
                    resampled = resample_poly(mono, up, down).astype(np.float32)

                if len(resampled) > target_len:
                    resampled = resampled[:target_len]
                elif len(resampled) < target_len:
                    resampled = np.pad(resampled, (0, target_len - len(resampled)))

                chunks_24k.append(resampled)

        return chunks_24k
    except Exception:
        # Fallback limpio y directo a FFmpeg (evita audioread y warnings en consola)
        return _extract_windows_via_ffmpeg(file_path)


def main():
    parser = argparse.ArgumentParser(description="Backfill MERT-v1-330M (1024D) en la base de datos.")
    parser.add_argument("--batch-size", type=int, default=16, help="Canciones por lote forward en GPU (default: 16)")
    parser.add_argument("--threads", type=int, default=12, help="Hilos de lectura paralela I/O (default: 12)")
    parser.add_argument("--limit", type=int, default=0, help="Límite opcional de canciones a procesar (0 = todas)")
    args = parser.parse_args()

    init_db()

    # Consultar canciones pendientes de MERT
    with get_db_connection() as conn:
        c = conn.cursor()
        c.execute("""
            SELECT id, file_path, title, artist
            FROM tracks
            WHERE status = 'COMPLETED'
              AND (mert_embedding_blob IS NULL OR length(mert_embedding_blob) < 10)
            ORDER BY id ASC;
        """)
        pending = c.fetchall()

    total_pending = len(pending)
    if total_pending == 0:
        print("[MERT Backfill] Todas las canciones de la base de datos ya tienen embeddings MERT calculados.")
        return

    if args.limit > 0:
        pending = pending[:args.limit]
        print(f"[MERT Backfill] Procesando muestra limitada a {len(pending)} pistas (de {total_pending} pendientes).")
    else:
        print(f"[MERT Backfill] Total de pistas pendientes de MERT: {total_pending}")

    print("\n[MERT Backfill] Inicializando modelo fundacional MERT-v1-330M en GPU CUDA...")
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    gpu_name = torch.cuda.get_device_name(0) if device_str == "cuda" else "CPU"
    print(f"[MERT Backfill] Dispositivo de aceleración: {device_str.upper()} ({gpu_name})")

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        MERT_MODEL_ID,
        cache_dir=str(MODEL_CACHE_DIR),
        trust_remote_code=True,
    )
    model = AutoModel.from_pretrained(
        MERT_MODEL_ID,
        cache_dir=str(MODEL_CACHE_DIR),
        trust_remote_code=True,
    ).to(device)
    model.eval()

    batch_size = max(1, args.batch_size)
    num_threads = max(1, args.threads)
    processed_count = 0
    start_time = time.perf_counter()
    ema_rate = None

    print(f"[MERT Backfill] Arrancando pipeline: {num_threads} hilos I/O + lotes de {batch_size} canciones en GPU.\n")

    try:
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            # Procesar en bloques de tamaño batch_size
            for i in range(0, len(pending), batch_size):
                t_batch_start = time.perf_counter()
                batch_rows = pending[i : i + batch_size]
                file_paths = [r["file_path"] for r in batch_rows]

                # 1. Carga paralela de fragmentos a 24 kHz
                chunks_results = list(executor.map(extract_mert_windows_from_file, file_paths))

                # Filtrar canciones válidas y aplanar ventanas para el pase forward en GPU
                valid_items = []
                invalid_items = []
                flat_chunks = []
                track_slices = []
                curr_idx = 0

                for r, chs in zip(batch_rows, chunks_results):
                    if chs is not None and len(chs) == MERT_NUM_WINDOWS:
                        valid_items.append(r)
                        flat_chunks.extend(chs)
                        track_slices.append((curr_idx, curr_idx + MERT_NUM_WINDOWS))
                        curr_idx += MERT_NUM_WINDOWS
                    else:
                        invalid_items.append(r)

                if invalid_items:
                    zero_blob = np.zeros(MERT_EMBEDDING_DIM, dtype=np.float32).tobytes()
                    with get_db_connection() as conn:
                        conn.executemany(
                            "UPDATE tracks SET mert_embedding_blob = ?, mert_embedding_json = NULL WHERE id = ?;",
                            [(zero_blob, r["id"]) for r in invalid_items],
                        )
                        conn.commit()
                    processed_count += len(invalid_items)

                if not flat_chunks:
                    continue

                # 2. Inferencia agrupada en GPU CUDA con autocast FP16
                inputs = processor(flat_chunks, sampling_rate=MERT_SAMPLE_RATE, return_tensors="pt")
                input_values = inputs["input_values"].to(device, non_blocking=True)

                use_amp = (device_str == "cuda")
                with torch.inference_mode(), torch.autocast(device_type=device_str, dtype=torch.float16, enabled=use_amp):
                    outputs = model(input_values, output_hidden_states=True)
                    # Estados ocultos capa 12 (armonía) y capa 24 (timbre)
                    p12 = outputs.hidden_states[12].mean(dim=1).cpu().numpy()
                    p24 = outputs.hidden_states[24].mean(dim=1).cpu().numpy()

                # 3. Agrupación y normalización por pista
                updates_to_db = []
                for (st, en), row in zip(track_slices, valid_items):
                    mean_12 = p12[st:en].mean(axis=0)
                    mean_24 = p24[st:en].mean(axis=0)

                    n12 = np.linalg.norm(mean_12)
                    if n12 > 1e-8:
                        mean_12 /= n12

                    n24 = np.linalg.norm(mean_24)
                    if n24 > 1e-8:
                        mean_24 /= n24

                    comb = 0.5 * mean_12 + 0.5 * mean_24
                    nc = np.linalg.norm(comb)
                    if nc > 1e-8:
                        comb /= nc

                    emb_blob = comb.astype(np.float32).tobytes()
                    updates_to_db.append((emb_blob, row["id"]))

                del inputs, input_values, outputs, p12, p24

                # 4. Commit atómico a SQLite
                if updates_to_db:
                    with get_db_connection() as conn:
                        conn.executemany(
                            "UPDATE tracks SET mert_embedding_blob = ?, mert_embedding_json = NULL WHERE id = ?;",
                            updates_to_db,
                        )
                        conn.commit()

                processed_count += len(valid_items)

                # Cálculo de tasa y ETA suavizados (media móvil)
                batch_dt = max(0.001, time.perf_counter() - t_batch_start)
                instant_rate = len(batch_rows) / batch_dt
                if ema_rate is None:
                    ema_rate = instant_rate
                else:
                    ema_rate = 0.25 * instant_rate + 0.75 * ema_rate

                rem = max(0, len(pending) - processed_count)
                eta_sec = rem / max(0.1, ema_rate)
                eta_h, rem_sec = divmod(int(eta_sec), 3600)
                eta_m, eta_s = divmod(rem_sec, 60)
                if eta_h > 0:
                    eta_str = f"{eta_h:02d}h {eta_m:02d}m"
                else:
                    eta_str = f"{eta_m:02d}m {eta_s:02d}s"

                last_track = valid_items[-1] if valid_items else (batch_rows[-1] if batch_rows else None)
                safe_title = (last_track['title'] or 'Pista')[:25] if last_track else 'Pista'
                safe_artist = (last_track['artist'] or '')[:18] if last_track else ''

                sys.stdout.write(
                    f"\r[{processed_count:05d}/{len(pending):05d}] "
                    f"{ema_rate:.1f} pistas/s | ETA: {eta_str} | "
                    f"Última: {safe_artist} - {safe_title:<25}"
                )
                sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n\n[MERT Backfill] Proceso pausado por el usuario. El progreso actual quedó guardado de forma atómica en SQLite.")
        print("[MERT Backfill] Puedes volver a ejecutar el comando en cualquier momento para reanudar.")
        return

    total_time = time.perf_counter() - start_time
    print(f"\n\n=======================================================")
    print(f"[MERT Backfill] ¡Completado con éxito!")
    print(f"Pistas procesadas: {processed_count}")
    print(f"Tiempo total: {total_time / 60.0:.2f} minutos ({processed_count / max(0.001, total_time):.1f} pistas/s)")
    print(f"Todos los embeddings de 1024 dimensiones han sido persistidos en SQLite.")
    print(f"=======================================================\n")

    # Invalidar caché de proyección para que el mapa 3D refleje MERT de inmediato
    from config import PROJECTION_CACHE_DIR
    if PROJECTION_CACHE_DIR.exists():
        for f in PROJECTION_CACHE_DIR.glob("*.npy"):
            try:
                f.unlink()
            except Exception:
                pass
    print("[MERT Backfill] Caché de proyecciones actualizada.")


if __name__ == "__main__":
    main()
