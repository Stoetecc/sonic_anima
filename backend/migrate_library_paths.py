"""Utilidad CLI segura para migrar rutas de biblioteca y ajustes al mover Sonic Anima de PC (SMB) a servidor local."""

from __future__ import annotations

from datetime import datetime, timezone
import argparse
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import DB_PATH
from database import normalize_plex_path
from services.chatbot_agent import sanitize_llm_base_url


def _norm_prefix(raw: str) -> str:
    return str(raw or "").strip().rstrip("\\/")


def _replace_prefix(value: str, old_prefix: str, new_prefix: str) -> Optional[str]:
    val = str(value or "").strip()
    if not val or not old_prefix or not new_prefix:
        return None
    old_clean = _norm_prefix(old_prefix)
    new_clean = _norm_prefix(new_prefix)
    if not old_clean:
        return None

    val_cmp = val.replace("/", "\\").lower()
    old_cmp = old_clean.replace("/", "\\").lower()
    new_cmp = new_clean.replace("/", "\\").lower()

    if val_cmp == new_cmp or val_cmp.startswith(new_cmp + "\\"):
        return None

    if val_cmp == old_cmp:
        return new_clean

    if val_cmp.startswith(old_cmp + "\\"):
        tail = val[len(old_clean) :].lstrip("\\/")
        sep = "\\" if ("\\" in new_clean or ":" in new_clean) else "/"
        return f"{new_clean}{sep}{tail.replace('/', sep)}" if tail else new_clean

    return None


def migrate_library_paths(
    db_path: Path,
    from_prefix: Optional[str],
    to_prefix: Optional[str],
    *,
    plex_url: Optional[str] = None,
    llm_url: Optional[str] = None,
    apply: bool = False,
    backup: bool = True,
    skip_disk_check: bool = False,
) -> Dict[str, Any]:
    if not db_path.exists():
        raise FileNotFoundError(f"Base de datos no encontrada: {db_path}")

    old_p = _norm_prefix(from_prefix or "")
    new_p = _norm_prefix(to_prefix or "")
    if bool(old_p) != bool(new_p):
        raise ValueError("Debes indicar tanto --from como --to para migrar rutas.")

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        track_updates: List[Tuple[str, str, int]] = []
        sample_new_paths: List[str] = []
        if old_p and new_p:
            rows = conn.execute("SELECT id, file_path, folder_root FROM tracks;").fetchall()
            for r in rows:
                old_fp = str(r["file_path"] or "")
                old_fr = str(r["folder_root"] or "")
                new_fp = _replace_prefix(old_fp, old_p, new_p)
                new_fr = _replace_prefix(old_fr, old_p, new_p)
                if new_fp is not None or new_fr is not None:
                    final_fp = new_fp if new_fp is not None else old_fp
                    final_fr = new_fr if new_fr is not None else old_fr
                    track_updates.append((final_fp, final_fr, int(r["id"])))
                    if len(sample_new_paths) < 5 and new_fp is not None:
                        sample_new_paths.append(final_fp)

        if apply and old_p and new_p and sample_new_paths and not skip_disk_check:
            existing = [p for p in sample_new_paths if Path(p).exists()]
            if not existing:
                raise RuntimeError(
                    "Ninguna de las rutas destino muestreadas existe en disco "
                    f"(ej. {sample_new_paths[0]}). Verifica --to o usa --skip-disk-check si estás preparando la BD offline."
                )

        plex_updates: List[Tuple[str, str, int]] = []
        if old_p and new_p:
            has_plex_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_plex_ratings';"
            ).fetchone()
            if has_plex_table:
                prows = conn.execute("SELECT id, file_path, file_path_norm FROM user_plex_ratings;").fetchall()
                for pr in prows:
                    old_pfp = str(pr["file_path"] or "")
                    new_pfp = _replace_prefix(old_pfp, old_p, new_p)
                    if new_pfp is not None:
                        norm_info = normalize_plex_path(new_pfp)
                        plex_updates.append((new_pfp, norm_info["canonical"], int(pr["id"])))

        settings_updates: Dict[str, str] = {}
        settings_rows = {
            str(r["key"]): str(r["value"] or "")
            for r in conn.execute("SELECT key, value FROM app_settings;").fetchall()
        }

        if old_p and new_p:
            last_folder = settings_rows.get("last_folder_path", "")
            new_last = _replace_prefix(last_folder, old_p, new_p)
            if new_last is not None:
                settings_updates["last_folder_path"] = new_last

            recent_raw = settings_rows.get("recent_folders", "")
            if recent_raw:
                try:
                    recent_list = json.loads(recent_raw)
                    if isinstance(recent_list, list):
                        changed = False
                        new_recent: List[str] = []
                        for item in recent_list:
                            rep = _replace_prefix(str(item or ""), old_p, new_p)
                            if rep is not None:
                                changed = True
                                new_recent.append(rep)
                            else:
                                new_recent.append(str(item or ""))
                        if changed:
                            settings_updates["recent_folders"] = json.dumps(new_recent, ensure_ascii=False)
                except Exception:
                    pass

        if plex_url is not None and plex_url.strip():
            settings_updates["plex_server_url"] = plex_url.strip().rstrip("/")

        if llm_url is not None and llm_url.strip():
            settings_updates["lyrics_ollama_base_url"] = sanitize_llm_base_url(llm_url)

        backup_path: Optional[Path] = None
        if apply:
            if backup:
                backup_path = db_path.with_name(f"{db_path.name}.pre_migrate.bak")
                shutil.copy2(db_path, backup_path)

            now_iso = datetime.now(timezone.utc).isoformat()
            with conn:
                if track_updates:
                    conn.executemany(
                        "UPDATE tracks SET file_path = ?, folder_root = ?, updated_at = ? WHERE id = ?;",
                        [(fp, fr, now_iso, tid) for fp, fr, tid in track_updates],
                    )
                if plex_updates:
                    conn.executemany(
                        "UPDATE user_plex_ratings SET file_path = ?, file_path_norm = ?, updated_at = ? WHERE id = ?;",
                        [(fp, fpn, now_iso, pid) for fp, fpn, pid in plex_updates],
                    )
                for k, v in settings_updates.items():
                    conn.execute(
                        """
                        INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET
                            value = excluded.value,
                            updated_at = excluded.updated_at;
                        """,
                        (k, v, now_iso),
                    )

        return {
            "applied": apply,
            "db_path": str(db_path),
            "backup_path": str(backup_path) if backup_path else None,
            "tracks_matched": len(track_updates),
            "plex_ratings_matched": len(plex_updates),
            "settings_updated": settings_updates,
            "sample_paths": sample_new_paths[:3],
        }
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Migra rutas de biblioteca (SMB -> disco local) y URLs locales en music_library.db."
    )
    parser.add_argument("--db", type=Path, default=DB_PATH, help="Ruta a music_library.db")
    parser.add_argument("--from", dest="from_prefix", default="", help="Prefijo origen (ej. \\\\NAS\\Music)")
    parser.add_argument("--to", dest="to_prefix", default="", help="Prefijo destino (ej. D:\\Music)")
    parser.add_argument("--plex-url", default=None, help="Nueva URL de Plex (ej. http://127.0.0.1:32400)")
    parser.add_argument("--llm-url", default=None, help="Nueva URL de LM Studio/Ollama (ej. http://127.0.0.1:1234/v1)")
    parser.add_argument("--apply", action="store_true", help="Aplica los cambios en la BD (por defecto solo dry-run)")
    parser.add_argument("--no-backup", action="store_true", help="No crear copia .pre_migrate.bak antes de aplicar")
    parser.add_argument("--skip-disk-check", action="store_true", help="Omite la comprobación de rutas destino en disco")
    args = parser.parse_args()

    result = migrate_library_paths(
        db_path=args.db,
        from_prefix=args.from_prefix or None,
        to_prefix=args.to_prefix or None,
        plex_url=args.plex_url,
        llm_url=args.llm_url,
        apply=bool(args.apply),
        backup=not bool(args.no_backup),
        skip_disk_check=bool(args.skip_disk_check),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not args.apply:
        print("\n[DRY-RUN] No se modificó la base de datos. Ejecuta con --apply para confirmar.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
