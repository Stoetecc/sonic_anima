"""Validador ligero de enlaces Markdown y citas archivo:linea para docs/map/ y AGENTS.md.

Inspirado en scripts/links.py de ICM (Interpretable Context Methodology).
Uso:
    backend\\.venv\\Scripts\\python.exe docs\\map\\check_links.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
MAP_DIR = Path(__file__).resolve().parent

# Enlaces markdown relativos: [texto](ruta.md) o [texto](ruta.md#ancla)
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")

# Citas de código con archivo:linea dentro de backticks, p. ej. `backend/main.py:248`
# o `backend/compute_worker.py:280-307`
CODE_CITE_RE = re.compile(
    r"`((?:backend|frontend|docs)/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+):(\d+)(?:-(\d+))?`"
)


def _iter_markdown_files() -> List[Path]:
    files = sorted(MAP_DIR.glob("*.md"))
    agents_md = REPO_ROOT / "AGENTS.md"
    if agents_md.exists():
        files.append(agents_md)
    return files


def check_all() -> Tuple[int, List[str]]:
    errors: List[str] = []
    checked = 0
    line_counts: dict[Path, int] = {}

    for md_file in _iter_markdown_files():
        text = md_file.read_text(encoding="utf-8")

        # 1. Comprobar enlaces Markdown relativos
        for match in MD_LINK_RE.finditer(text):
            raw_target = match.group(1).strip()
            if raw_target.startswith(("http://", "https://", "mailto:", "#", "file://")):
                continue
            target_path_str = raw_target.split("#", 1)[0]
            if not target_path_str:
                continue
            checked += 1
            resolved = (md_file.parent / target_path_str).resolve()
            if not resolved.exists():
                errors.append(
                    f"[LINK] {md_file.relative_to(REPO_ROOT)} -> '{raw_target}' no existe"
                )

        # 2. Comprobar citas archivo:linea
        for match in CODE_CITE_RE.finditer(text):
            rel_path, start_str, end_str = match.group(1), match.group(2), match.group(3)
            start_line = int(start_str)
            end_line = int(end_str) if end_str else start_line
            target_file = (REPO_ROOT / rel_path).resolve()
            checked += 1

            if not target_file.exists():
                errors.append(
                    f"[CITE] {md_file.relative_to(REPO_ROOT)} -> '{rel_path}' no existe"
                )
                continue

            if target_file not in line_counts:
                line_counts[target_file] = len(
                    target_file.read_text(encoding="utf-8", errors="replace").splitlines()
                )
            total_lines = line_counts[target_file]

            if start_line < 1 or end_line < start_line or end_line > total_lines:
                errors.append(
                    f"[LINE] {md_file.relative_to(REPO_ROOT)} -> '{rel_path}:{start_str}' "
                    f"fuera de rango (1..{total_lines})"
                )

    return checked, errors


def main() -> int:
    checked, errors = check_all()
    if errors:
        print(f"FAIL: {len(errors)} error(es) en {checked} referencias comprobadas:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(f"OK: {checked} enlaces y citas archivo:linea verificados en docs/map/ y AGENTS.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
