"""Auditor de duplicados acústicos, versiones en vivo, remixes y gemelos sónicos (#51).

Cálculo matricial por bloques en NumPy float32 (0 MB VRAM, RAM acotada) sobre
embeddings CLAP (512D), MERT (1024D) o espacio híbrido. 100% read-only: jamás
borra archivos de disco (protege la biblioteca y el contrato con consumidores externos Read-Only).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from database import DB_PATH, get_db_connection

DuplicateSpace = Literal["clap", "mert", "hybrid"]
DuplicateCategory = Literal["exact_or_transcode", "live_or_acoustic", "remix_or_edit", "sonic_twin"]

_LOSSLESS_FORMATS = {"flac", "wav", "alac", "aiff", "ape", "wv", "dsd", "dsf"}
_LIVE_RE = re.compile(
    r"\b(live|en\s+vivo|directo|unplugged|acoustic|ac[uú]stico|session|sesi[oó]n|demo|bootleg|mtv)\b",
    re.IGNORECASE,
)
_REMIX_RE = re.compile(
    r"\b(remix|mix|edit|radio|extended|dub|vip|remaster(?:ed)?|re-?issue|deluxe|version|versi[oó]n|instrumental|karaoke)\b",
    re.IGNORECASE,
)
_PAREN_STRIP_RE = re.compile(r"\s*[\(\[\{][^\)\]\}]*[\)\]\}]\s*")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _norm_base_title(title: str) -> str:
    stripped = _PAREN_STRIP_RE.sub(" ", (title or "").lower()).strip()
    return _NON_ALNUM_RE.sub(" ", stripped).strip()


def _norm_artist(artist: str) -> str:
    return _NON_ALNUM_RE.sub(" ", (artist or "").lower()).strip()


def _unpack_blob(blob: Any, expected_dim: Optional[int] = None) -> Optional[np.ndarray]:
    if not blob:
        return None
    try:
        arr = np.frombuffer(blob, dtype=np.float32)
    except Exception:
        return None
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    if expected_dim is not None and arr.size != expected_dim:
        return None
    norm = float(np.linalg.norm(arr))
    if norm < 1e-6:
        return None
    return (arr / norm).astype(np.float32)


def _quality_score(row: Dict[str, Any]) -> Tuple[int, int, int, int, float, int]:
    fmt = str(row.get("format") or "").strip().lower().lstrip(".")
    is_lossless = 1 if fmt in _LOSSLESS_FORMATS else 0
    bit_depth = int(row.get("bit_depth") or 0)
    sample_rate = int(row.get("sample_rate") or 0)
    bitrate = int(row.get("bitrate_kbps") or 0)
    rating = float(row.get("user_rating") or 0.0)
    plays = int(row.get("user_play_count") or 0)
    return (is_lossless, bit_depth, sample_rate, bitrate, rating, plays)


def _classify_group(members: List[Dict[str, Any]], max_sim: float) -> DuplicateCategory:
    titles_raw = [f"{m['title']} {m['album']}" for m in members]
    base_titles = {_norm_base_title(m["title"]) for m in members if _norm_base_title(m["title"])}
    same_base_title = len(base_titles) <= 1 and len(members) >= 2
    live_flags = {bool(m.get("is_live")) for m in members}
    has_live_marker = any(_LIVE_RE.search(t) for t in titles_raw)
    has_remix_marker = any(_REMIX_RE.search(t) for t in titles_raw)

    durs = [float(m.get("duration_sec") or 0.0) for m in members if float(m.get("duration_sec") or 0.0) > 0]
    dur_spread = (max(durs) - min(durs)) if len(durs) >= 2 else 0.0

    if len(live_flags) > 1 or (has_live_marker and same_base_title):
        return "live_or_acoustic"
    if has_remix_marker and same_base_title:
        return "remix_or_edit"
    if same_base_title and max_sim >= 0.985 and dur_spread <= 2.5:
        return "exact_or_transcode"
    if same_base_title and dur_spread > 8.0:
        return "remix_or_edit"
    return "sonic_twin"


def _load_candidate_matrix(
    space: DuplicateSpace,
    db_path: Path,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id, file_path, title, artist, album, genre, format,
                bitrate_kbps, sample_rate, bit_depth, file_size_bytes,
                is_live, user_rating, user_play_count,
                scalar_metrics_json, deep_embedding_blob, mert_embedding_blob
            FROM tracks
            WHERE status = 'COMPLETED';
            """
        ).fetchall()

    meta: List[Dict[str, Any]] = []
    vectors: List[np.ndarray] = []

    for r in rows:
        clap = _unpack_blob(r["deep_embedding_blob"], expected_dim=None)
        mert = _unpack_blob(r["mert_embedding_blob"], expected_dim=None)

        vec: Optional[np.ndarray] = None
        if space == "clap":
            vec = clap
        elif space == "mert":
            vec = mert
        else:
            if clap is not None and mert is not None:
                merged = np.concatenate([clap, mert]).astype(np.float32)
                n = float(np.linalg.norm(merged))
                if n > 1e-6:
                    vec = merged / n
            elif clap is not None:
                vec = clap
            elif mert is not None:
                vec = mert

        if vec is None:
            continue

        try:
            scalars = json.loads(r["scalar_metrics_json"] or "{}")
        except Exception:
            scalars = {}

        meta.append({
            "id": int(r["id"]),
            "file_path": str(r["file_path"] or ""),
            "title": str(r["title"] or ""),
            "artist": str(r["artist"] or ""),
            "artist_norm": _norm_artist(str(r["artist"] or "")),
            "album": str(r["album"] or ""),
            "genre": str(r["genre"] or ""),
            "format": str(r["format"] or ""),
            "bitrate_kbps": int(r["bitrate_kbps"]) if r["bitrate_kbps"] is not None else None,
            "sample_rate": int(r["sample_rate"]) if r["sample_rate"] is not None else None,
            "bit_depth": int(r["bit_depth"]) if r["bit_depth"] is not None else None,
            "file_size_bytes": int(r["file_size_bytes"] or 0),
            "duration_sec": float(scalars.get("duration_sec") or 0.0),
            "is_live": bool(int(r["is_live"] or 0)),
            "user_rating": float(r["user_rating"] or 0.0),
            "user_play_count": int(r["user_play_count"] or 0),
        })
        vectors.append(vec)

    if not vectors:
        return [], np.empty((0, 0), dtype=np.float32)

    # Homogeneizar dimensión por si hubiese alguna fila con embedding heredado distinto
    dim_counts: Dict[int, int] = {}
    for v in vectors:
        dim_counts[v.size] = dim_counts.get(v.size, 0) + 1
    dominant_dim = max(dim_counts, key=lambda d: dim_counts[d])
    filtered_meta: List[Dict[str, Any]] = []
    filtered_vecs: List[np.ndarray] = []
    for m, v in zip(meta, vectors):
        if v.size == dominant_dim:
            filtered_meta.append(m)
            filtered_vecs.append(v)

    mat = np.vstack(filtered_vecs).astype(np.float32)
    return filtered_meta, mat


def scan_acoustic_duplicates(
    space: DuplicateSpace = "clap",
    min_similarity: float = 0.94,
    max_groups: int = 150,
    same_artist_only: bool = False,
    category_filter: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    threshold = max(0.80, min(0.9999, float(min_similarity)))
    cap_groups = max(1, min(500, int(max_groups)))
    max_group_size = 12

    meta, mat = _load_candidate_matrix(space, db_path)
    n_tracks = len(meta)
    if n_tracks < 2 or mat.size == 0:
        return {
            "space": space,
            "min_similarity": threshold,
            "scanned_tracks": n_tracks,
            "total_groups": 0,
            "reclaimable_bytes": 0,
            "category_counts": {},
            "execution_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "groups": [],
        }

    # Calcular pares sobre umbral por bloques (RAM acotada, 0 VRAM)
    block_size = 2048
    adj: Dict[int, List[Tuple[int, float]]] = {}
    for start in range(0, n_tracks, block_size):
        end = min(n_tracks, start + block_size)
        sims = mat[start:end] @ mat.T
        rows_idx, cols_idx = np.where(sims >= threshold)
        for r_loc, c in zip(rows_idx.tolist(), cols_idx.tolist()):
            i = start + r_loc
            j = c
            if j <= i:
                continue
            if same_artist_only and meta[i]["artist_norm"] != meta[j]["artist_norm"]:
                continue
            sc = float(sims[r_loc, c])
            adj.setdefault(i, []).append((j, sc))
            adj.setdefault(j, []).append((i, sc))

    # Agrupación anti-snowball: cada miembro debe tener similitud >= threshold con la semilla
    visited: set[int] = set()
    raw_groups: List[Dict[str, Any]] = []
    category_counts: Dict[str, int] = {}
    total_reclaimable = 0

    # Priorizar semillas con más conexiones y mayor calidad
    seeds = sorted(adj.keys(), key=lambda i: (-len(adj[i]), -_quality_score(meta[i])[0], i))
    for seed in seeds:
        if seed in visited:
            continue
        neighbors = sorted(adj[seed], key=lambda pair: -pair[1])
        member_indices = [seed]
        pair_sims: Dict[int, float] = {seed: 1.0}
        for nb, sc in neighbors:
            if nb in visited or len(member_indices) >= max_group_size:
                continue
            member_indices.append(nb)
            pair_sims[nb] = sc

        if len(member_indices) < 2:
            continue
        visited.update(member_indices)

        members_full = []
        for idx in member_indices:
            m = dict(meta[idx])
            m["similarity_to_keeper"] = round(pair_sims[idx], 5)
            members_full.append(m)

        # Seleccionar keeper de máxima calidad
        keeper = max(members_full, key=_quality_score)
        keeper_id = int(keeper["id"])
        keeper_matrix_idx = next(idx for idx in member_indices if int(meta[idx]["id"]) == keeper_id)

        # Recalcular similitud exacta respecto al keeper elegido
        for m, idx in zip(members_full, member_indices):
            if idx == keeper_matrix_idx:
                m["similarity_to_keeper"] = 1.0
            else:
                m["similarity_to_keeper"] = round(
                    float(np.clip(mat[idx] @ mat[keeper_matrix_idx], -1.0, 1.0)), 5
                )

        max_sim = max(float(m["similarity_to_keeper"]) for m in members_full if int(m["id"]) != keeper_id)
        category = _classify_group(members_full, max_sim)
        category_counts[category] = category_counts.get(category, 0) + 1

        reclaimable = sum(
            int(m["file_size_bytes"]) for m in members_full if int(m["id"]) != keeper_id
        )
        if category == "exact_or_transcode":
            total_reclaimable += reclaimable

        if category_filter and category_filter != "all" and category != category_filter:
            continue

        members_sorted = sorted(
            members_full,
            key=lambda m: (0 if int(m["id"]) == keeper_id else 1, -float(m["similarity_to_keeper"])),
        )
        raw_groups.append({
            "group_id": f"{category}-{keeper_id}",
            "relationship_type": category,
            "max_similarity": round(max_sim, 5),
            "recommended_keeper_id": keeper_id,
            "reclaimable_bytes": reclaimable,
            "members": [
                {
                    "id": m["id"],
                    "title": m["title"],
                    "artist": m["artist"],
                    "album": m["album"],
                    "genre": m["genre"],
                    "format": m["format"],
                    "bitrate_kbps": m["bitrate_kbps"],
                    "sample_rate": m["sample_rate"],
                    "bit_depth": m["bit_depth"],
                    "file_size_bytes": m["file_size_bytes"],
                    "duration_sec": round(m["duration_sec"], 2),
                    "is_live": m["is_live"],
                    "user_rating": m["user_rating"],
                    "user_play_count": m["user_play_count"],
                    "similarity": m["similarity_to_keeper"],
                    "is_keeper": int(m["id"]) == keeper_id,
                }
                for m in members_sorted
            ],
        })

    raw_groups.sort(key=lambda g: (-float(g["max_similarity"]), -int(g["reclaimable_bytes"])))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "space": space,
        "min_similarity": threshold,
        "scanned_tracks": n_tracks,
        "total_groups": len(raw_groups),
        "reclaimable_bytes": total_reclaimable,
        "category_counts": category_counts,
        "execution_time_ms": elapsed_ms,
        "groups": raw_groups[:cap_groups],
    }
