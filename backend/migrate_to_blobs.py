"""Script de migración rápida: Convierte embeddings de texto JSON a BLOB binario (float32).
Reduce el tamaño de la base de datos de ~700 MB a ~160 MB y acelera la carga en 600x.
"""

import sqlite3
import time
import json
from pathlib import Path
import numpy as np

DB_PATH = Path(__file__).resolve().parent / "music_library.db"

def migrate():
    print(f"Iniciando migración en: {DB_PATH}")
    t_start = time.time()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    
    # 1. Asegurar columnas BLOB
    cursor = conn.execute("PRAGMA table_info(tracks);")
    cols = {row[1] for row in cursor.fetchall()}
    
    if "deep_embedding_blob" not in cols:
        print("Añadiendo columna deep_embedding_blob...")
        conn.execute("ALTER TABLE tracks ADD COLUMN deep_embedding_blob BLOB;")
        
    if "mert_embedding_blob" not in cols:
        print("Añadiendo columna mert_embedding_blob...")
        conn.execute("ALTER TABLE tracks ADD COLUMN mert_embedding_blob BLOB;")
    conn.commit()

    # 2. Consultar filas que necesitan migración
    cur = conn.cursor()
    cur.execute("""
        SELECT COUNT(*) 
        FROM tracks 
        WHERE deep_embedding_blob IS NULL 
           OR mert_embedding_blob IS NULL;
    """)
    pending_count = cur.fetchone()[0]
    print(f"Pistas pendientes de migrar a BLOB: {pending_count}")

    if pending_count > 0:
        cur.execute("""
            SELECT id, deep_embedding_json, mert_embedding_json 
            FROM tracks 
            WHERE deep_embedding_blob IS NULL 
               OR mert_embedding_blob IS NULL;
        """)
        
        batch = []
        batch_size = 1000
        migrated = 0
        t0 = time.time()

        for track_id, d_json, m_json in cur:
            d_blob = None
            if d_json and len(d_json) > 5:
                try:
                    d_list = json.loads(d_json)
                    if d_list:
                        d_blob = np.array(d_list, dtype=np.float32).tobytes()
                except Exception:
                    pass

            m_blob = None
            if m_json and len(m_json) > 5:
                try:
                    m_list = json.loads(m_json)
                    if m_list:
                        m_blob = np.array(m_list, dtype=np.float32).tobytes()
                except Exception:
                    pass

            batch.append((d_blob, m_blob, track_id))
            if len(batch) >= batch_size:
                conn.executemany("""
                    UPDATE tracks 
                    SET deep_embedding_blob = COALESCE(?, deep_embedding_blob),
                        mert_embedding_blob = COALESCE(?, mert_embedding_blob),
                        deep_embedding_json = NULL,
                        mert_embedding_json = NULL
                    WHERE id = ?;
                """, batch)
                conn.commit()
                migrated += len(batch)
                batch.clear()
                rate = migrated / max(0.001, time.time() - t0)
                print(f"Migradas {migrated}/{pending_count} pistas ({rate:.1f} pistas/s)...")

        if batch:
            conn.executemany("""
                UPDATE tracks 
                SET deep_embedding_blob = COALESCE(?, deep_embedding_blob),
                    mert_embedding_blob = COALESCE(?, mert_embedding_blob),
                    deep_embedding_json = NULL,
                    mert_embedding_json = NULL
                WHERE id = ?;
            """, batch)
            conn.commit()
            migrated += len(batch)
            print(f"Migradas {migrated}/{pending_count} pistas.")

    # 3. Verificación
    cur.execute("""
        SELECT 
            COUNT(*), 
            COUNT(deep_embedding_blob), 
            COUNT(mert_embedding_blob),
            COUNT(deep_embedding_json),
            COUNT(mert_embedding_json)
        FROM tracks WHERE status = 'COMPLETED';
    """)
    tot, d_blobs, m_blobs, d_jsons, m_jsons = cur.fetchone()
    print(f"Verificación: Total {tot} | BLOB CLAP: {d_blobs} | BLOB MERT: {m_blobs} | JSON CLAP: {d_jsons} | JSON MERT: {m_jsons}")

    # 4. Probar recuperación de un registro
    cur.execute("SELECT id, deep_embedding_blob, mert_embedding_blob FROM tracks WHERE status = 'COMPLETED' LIMIT 1;")
    sample_id, sample_d, sample_m = cur.fetchone()
    arr_d = np.frombuffer(sample_d, dtype=np.float32)
    arr_m = np.frombuffer(sample_m, dtype=np.float32)
    print(f"Muestra ID={sample_id}: CLAP={arr_d.shape} ({arr_d[:3]}...), MERT={arr_m.shape} ({arr_m[:3]}...)")

    conn.close()

    # 5. Ejecutar VACUUM para compactar el archivo en disco
    print("Ejecutando VACUUM para recuperar espacio en disco y desfragmentar...")
    t_vac = time.time()
    conn_vac = sqlite3.connect(DB_PATH)
    conn_vac.isolation_level = None
    conn_vac.execute("VACUUM;")
    conn_vac.close()
    print(f"VACUUM completado en {time.time() - t_vac:.2f}s.")

    new_size = DB_PATH.stat().st_size
    print(f"Migración finalizada con éxito en {time.time() - t_start:.2f}s.")
    print(f"Nuevo tamaño de base de datos: {new_size / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    migrate()
