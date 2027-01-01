"""Harness offline reproducible de evaluación de calidad RAG (#61 / TASK-052).

Evalúa `Recall@5`, `Recall@10`, `MRR` y latencia (`mean` / `p95` ms) por categoría
(lírica, acústica, temporal e híbrida) sobre un corpus curado bilingüe ES/EN (40 consultas).

Uso:
  backend\\.venv\\Scripts\\python.exe backend\\tests\\benchmark_rag.py --self-test
  backend\\.venv\\Scripts\\python.exe backend\\tests\\benchmark_rag.py --w-e5 0.65 --w-bm25 0.35 --no-reranker
  backend\\.venv\\Scripts\\python.exe backend\\tests\\benchmark_rag.py --save-baseline baseline_rag.json
  backend\\.venv\\Scripts\\python.exe backend\\tests\\benchmark_rag.py --compare-baseline baseline_rag.json
  backend\\.venv\\Scripts\\python.exe backend\\tests\\benchmark_rag.py --use-real-db
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import services.chatbot_agent as ca
from database import DB_PATH, get_db_connection, init_db, save_lastfm_scrobbles_batch, save_track_lyrics_atomic


EMBED_DIM = 32
CLAP_DIM = 16


def _hash_vec(text: str, dim: int) -> np.ndarray:
    """Vector determinista normalizado L2 basado en n-gramas de palabras para evaluación offline."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = [t.strip(".,;:!?\"'()[]") for t in (text or "").lower().split()]
    for tok in tokens:
        if len(tok) < 2:
            continue
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 1e-6 else vec


def _build_synthetic_fixture(tmp_dir: Path) -> Tuple[Path, Dict[str, Any], List[Dict[str, Any]]]:
    db_path = tmp_dir / "rag_bench.db"
    init_db(db_path)

    now = datetime.now(timezone.utc)
    recent_iso = (now - timedelta(days=3)).strftime("%Y-%m-%d")
    old_iso = (now - timedelta(days=240)).strftime("%Y-%m-%d")
    added_recent = (now - timedelta(days=5)).isoformat()
    added_old = (now - timedelta(days=400)).isoformat()

    specs = [
        # (id, title, artist, genre, lang, theme_id, bpm, energy, bright, dr, bpb, plays, rating, last_played, added, lyrics)
        (1, "Lluvia de Otoño", "Elena Luz", "Indie Folk", "es", 3, 78, 0.28, 1200, 11.5, 4, 42, 5.0, recent_iso, added_old, "lluvia cristal ventanas melancolia otoño recuerdos calles vacias"),
        (2, "Ceniza y Despedida", "Viento Sur", "Rock Alternativo", "es", 2, 92, 0.55, 2100, 8.2, 4, 18, 4.0, old_iso, added_old, "adiós ruptura cicatrices cartas rotas silencio invierno"),
        (3, "Neón en la Autopista", "Cromo Nocturno", "Synthwave", "es", 6, 128, 0.86, 3800, 6.4, 4, 65, 4.5, recent_iso, added_recent, "velocidad luces neon noche carretera horizonte sintetizador"),
        (4, "Furia del Metal", "Forja Gris", "Heavy Metal", "es", 14, 168, 0.96, 4200, 5.0, 4, 29, 4.5, recent_iso, added_old, "ira fuego batalla hierro grito guerra furia tormenta"),
        (5, "Midnight Saxophone", "Blue Harbor", "Jazz", "en", 1, 88, 0.34, 1500, 13.8, 3, 51, 5.0, recent_iso, added_old, "midnight rain velvet romance saxophone whisper slow dance love"),
        (6, "Broken Mirrors", "Hollow Echo", "Post-Punk", "en", 9, 136, 0.72, 2900, 7.5, 4, 12, 3.5, old_iso, added_old, "anxiety insomnia panic mirrors shadow trauma breathing dark"),
        (7, "Cosmic Voyager", "Astral Drift", "Ambient", "en", 18, 72, 0.22, 980, 14.2, 4, 8, 4.0, old_iso, added_recent, "galaxies starlight nebula spaceship void cosmos horizon orbit"),
        (8, "Vals del Reloj", "Sombra Fina", "Progressive Rock", "es", 13, 114, 0.62, 2400, 12.1, 5, 22, 4.5, recent_iso, added_old, "tiempo reloj absurdo existencia nada destino pregunta infinito"),
        (9, "Asfalto y Barrio", "Calle 12", "Hip-Hop", "es", 19, 96, 0.78, 2600, 6.8, 4, 37, 4.0, recent_iso, added_old, "barrio asfalto esquina sirenas respeto calle noche crimen"),
        (10, "Bosque de Cristal", "Aura Verde", "Dream Pop", "es", 4, 102, 0.44, 2800, 10.6, 4, 15, 4.5, old_iso, added_recent, "bosque montaña viento agua naturaleza rio hoja libertad"),
        (11, "Golden Sunrise", "Solar Fields Trio", "Electronic", "en", 12, 122, 0.80, 3500, 8.9, 4, 44, 5.0, recent_iso, added_old, "sunrise hope rising morning light dancing smiling alive"),
        (12, "Empty Bottle Blues", "Delta Train", "Blues", "en", 16, 84, 0.41, 1400, 11.9, 4, 30, 4.0, old_iso, added_old, "whiskey bottle addiction smoke midnight bar regret"),
    ]

    # Expandir a 48 pistas añadiendo ruido realista de fondo
    all_specs = list(specs)
    for idx in range(13, 49):
        all_specs.append((
            idx,
            f"Background Track {idx}",
            f"Studio Artist {idx % 9}",
            "Pop" if idx % 2 == 0 else "Rock",
            "es" if idx % 3 == 0 else "en",
            (idx % 16) + 1,
            90 + (idx * 3) % 70,
            0.35 + ((idx % 6) * 0.1),
            1600 + (idx * 90) % 2000,
            7.0 + (idx % 6),
            4,
            idx % 15,
            3.0 if idx % 4 == 0 else 0.0,
            old_iso if idx % 2 == 0 else recent_iso,
            added_old,
            f"generic verse chorus melody rhythm night day token{idx}",
        ))

    corpus: List[Dict[str, Any]] = []
    emb_rows: List[np.ndarray] = []
    clap_rows: List[np.ndarray] = []
    chunk_embs: List[np.ndarray] = []
    chunk_texts: List[str] = []
    chunk_ranges: List[Tuple[int, int]] = []

    scrobble_rows: List[Dict[str, Any]] = []
    recent_epoch = int((now - timedelta(days=2)).timestamp())
    old_epoch = int((now - timedelta(days=200)).timestamp())

    with get_db_connection(db_path) as conn:
        for (tid, title, artist, genre, lang, theme_id, bpm, energy, bright, dr, bpb, plays, rating, lp, added, lyrics) in all_specs:
            conn.execute(
                """
                INSERT INTO tracks (
                    id, file_path, file_name, title, artist, album, genre, year,
                    status, preset_analyzed, preset_level, user_play_count, user_rating,
                    last_played_at, file_added_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'COMPLETED', 'DEEP', 2, ?, ?, ?, ?, ?);
                """,
                (tid, f"M:\\{tid}.flac", f"{tid}.flac", title, artist, f"Album {tid}", genre, 2000 + (tid % 25), plays, rating, lp, added, now.isoformat()),
            )
            save_track_lyrics_atomic(
                track_id=tid,
                lyrics_status="found",
                source="lrclib",
                language=lang,
                is_synced=0,
                plain_lyrics=lyrics,
                synced_lrc="",
                title=title,
                artist=artist,
                db_path=db_path,
                conn=conn,
                auto_commit=False,
            )
            corpus.append({
                "id": tid,
                "title": title,
                "artist": artist,
                "album": f"Album {tid}",
                "genre": genre,
                "macro_genre_id": 1,
                "macro_genre": genre,
                "clean_subgenres": [],
                "year": 2000 + (tid % 25),
                "language": lang,
                "lyrics_status": "found",
                "is_instrumental": 0,
                "is_live": 0,
                "bpm": float(bpm),
                "rms_energy_mean": float(energy),
                "spectral_centroid_mean": float(bright),
                "dynamic_range_db": float(dr),
                "beats_per_bar": int(bpb),
                "meter_complexity": 0.65 if bpb != 4 else 0.1,
                "user_play_count": int(plays),
                "user_rating": float(rating),
                "last_played_at": lp,
                "file_added_at": added,
                "macro_theme_id": theme_id,
                "macro_theme_name": f"Tema {theme_id}",
                "macro_theme_color": "#38bdf8",
                "sub_topics": [],
                "summary": lyrics,
                "plain_snippet": lyrics,
                "emotional_tone": "intenso" if energy > 0.7 else "calmado",
                "key_quote": lyrics[:40],
                "external_tags": [],
            })
            v = _hash_vec(f"{title} {genre} {lyrics}", EMBED_DIM)
            emb_rows.append(v)
            clap_rows.append(_hash_vec(f"{genre} bpm{int(bpm//20)} energy{int(energy*5)}", CLAP_DIM))
            start_i = len(chunk_embs)
            chunk_embs.append(_hash_vec(lyrics, EMBED_DIM))
            chunk_texts.append(lyrics)
            chunk_ranges.append((start_i, len(chunk_embs)))

            if tid in (1, 3, 5, 11):
                scrobble_rows.append({
                    "track_id": tid,
                    "artist": artist,
                    "track_title": title,
                    "album": f"Album {tid}",
                    "timestamp_epoch": recent_epoch - tid * 60,
                    "timestamp_iso": now.isoformat(),
                })
            elif tid in (2, 6, 12):
                scrobble_rows.append({
                    "track_id": tid,
                    "artist": artist,
                    "track_title": title,
                    "album": f"Album {tid}",
                    "timestamp_epoch": old_epoch - tid * 60,
                    "timestamp_iso": old_iso,
                })
        conn.commit()

    save_lastfm_scrobbles_batch(scrobble_rows, db_path=db_path)

    bundle = {
        "corpus": corpus,
        "emb_matrix": np.vstack(emb_rows).astype(np.float32),
        "lyric_valid_mask": np.ones(len(corpus), dtype=bool),
        "chunk_emb_matrix": np.vstack(chunk_embs).astype(np.float32),
        "chunk_texts": chunk_texts,
        "track_chunk_ranges": np.array(chunk_ranges, dtype=np.int64),
        "clap_matrix": np.vstack(clap_rows).astype(np.float32),
        "artist_catalog": [],
        "album_catalog": [],
        "genre_catalog": [],
    }

    recent_from = (now - timedelta(days=10)).strftime("%Y-%m-%d")
    recent_to = now.strftime("%Y-%m-%d")
    queries = [
        # LÍRICAS (12)
        {"cat": "lyrical", "expected": {1}, "args": {"lyric_query": "lluvia cristal ventanas melancolia otoño"}},
        {"cat": "lyrical", "expected": {2}, "args": {"lyric_query": "adiós ruptura cicatrices cartas rotas"}},
        {"cat": "lyrical", "expected": {3}, "args": {"lyric_query": "luces neon noche carretera horizonte"}},
        {"cat": "lyrical", "expected": {4}, "args": {"lyric_query": "ira fuego batalla hierro guerra"}},
        {"cat": "lyrical", "expected": {5}, "args": {"lyric_query": "midnight rain velvet saxophone romance"}},
        {"cat": "lyrical", "expected": {6}, "args": {"lyric_query": "anxiety insomnia panic mirrors trauma"}},
        {"cat": "lyrical", "expected": {7}, "args": {"lyric_query": "galaxies starlight nebula spaceship cosmos"}},
        {"cat": "lyrical", "expected": {8}, "args": {"lyric_query": "tiempo reloj absurdo existencia infinito"}},
        {"cat": "lyrical", "expected": {9}, "args": {"lyric_query": "barrio asfalto esquina sirenas calle"}},
        {"cat": "lyrical", "expected": {10}, "args": {"lyric_query": "bosque montaña viento agua naturaleza"}},
        {"cat": "lyrical", "expected": {11}, "args": {"lyric_query": "sunrise hope rising morning light"}},
        {"cat": "lyrical", "expected": {12}, "args": {"lyric_query": "whiskey bottle addiction smoke regret"}},
        # ACÚSTICAS (10)
        {"cat": "acoustic", "expected": {4}, "args": {"bpm_range": [160, 180], "sort_by": "fastest_bpm"}},
        {"cat": "acoustic", "expected": {7}, "args": {"bpm_range": [65, 76], "sort_by": "slowest_bpm"}},
        {"cat": "acoustic", "expected": {5}, "args": {"dynamic_range_min": 13.0, "odd_or_ternary_meter": True}},
        {"cat": "acoustic", "expected": {8}, "args": {"odd_or_ternary_meter": True, "bpm_range": [105, 120]}},
        {"cat": "acoustic", "expected": {3}, "args": {"bpm_range": [125, 132], "brightness_range": [3600, 4000]}},
        {"cat": "acoustic", "expected": {7}, "args": {"brightness_range": [800, 1100], "dynamic_range_min": 13.5}},
        {"cat": "acoustic", "expected": {4}, "args": {"dynamic_range_max": 5.5, "bpm_range": [155, 180]}},
        {"cat": "acoustic", "expected": {1}, "args": {"bpm_range": [75, 81], "brightness_range": [1100, 1300]}},
        {"cat": "acoustic", "expected": {11}, "args": {"bpm_range": [119, 125], "brightness_range": [3300, 3600]}},
        {"cat": "acoustic", "expected": {10}, "args": {"bpm_range": [100, 105], "brightness_range": [2700, 2900]}},
        # TEMPORALES (8)
        {"cat": "temporal", "expected": {1, 3, 5, 11}, "args": {"played_date_range": [recent_from, recent_to], "sort_by": "most_played_in_period"}},
        {"cat": "temporal", "expected": {3}, "args": {"added_within_days": 14, "bpm_range": [120, 140]}},
        {"cat": "temporal", "expected": {7}, "args": {"added_within_days": 14, "bpm_range": [60, 80]}},
        {"cat": "temporal", "expected": {10}, "args": {"added_within_days": 14, "bpm_range": [95, 110]}},
        {"cat": "temporal", "expected": {1, 5, 11}, "args": {"only_favorites": True, "min_rating": 5.0}},
        {"cat": "temporal", "expected": {2, 6, 12}, "args": {"not_played_since_days": 120, "min_rating": 3.5}},
        {"cat": "temporal", "expected": {3}, "args": {"only_favorites": True, "min_play_count": 60}},
        {"cat": "temporal", "expected": {1}, "args": {"only_favorites": True, "min_rating": 5.0, "explicit_language": "es"}},
        # HÍBRIDAS (10)
        {"cat": "hybrid", "expected": {1}, "args": {"lyric_query": "lluvia otoño melancolia", "explicit_language": "es", "bpm_range": [70, 85]}},
        {"cat": "hybrid", "expected": {5}, "args": {"lyric_query": "saxophone midnight love", "explicit_language": "en", "odd_or_ternary_meter": True}},
        {"cat": "hybrid", "expected": {4}, "args": {"lyric_query": "ira batalla guerra", "bpm_range": [160, 180]}},
        {"cat": "hybrid", "expected": {8}, "args": {"lyric_query": "reloj absurdo existencia", "odd_or_ternary_meter": True}},
        {"cat": "hybrid", "expected": {3}, "args": {"lyric_query": "neon carretera noche", "added_within_days": 14}},
        {"cat": "hybrid", "expected": {6}, "args": {"lyric_query": "insomnia anxiety trauma", "not_played_since_days": 100}},
        {"cat": "hybrid", "expected": {11}, "args": {"lyric_query": "sunrise hope morning", "only_favorites": True, "min_rating": 5.0}},
        {"cat": "hybrid", "expected": {12}, "args": {"lyric_query": "whiskey addiction regret", "not_played_since_days": 100}},
        {"cat": "hybrid", "expected": {9}, "args": {"lyric_query": "barrio asfalto sirenas", "explicit_language": "es", "bpm_range": [90, 102]}},
        {"cat": "hybrid", "expected": {10}, "args": {"lyric_query": "bosque montaña viento", "added_within_days": 14, "explicit_language": "es"}},
    ]
    return db_path, bundle, queries


def _run_benchmark(
    db_path: Path,
    bundle: Dict[str, Any],
    queries: List[Dict[str, Any]],
    fusion_weights: Dict[str, float],
    use_real_neural: bool = False,
) -> Dict[str, Any]:
    tb = ca.LibraryAgentToolbox(bundle, db_path=db_path, top_k=20, fusion_weights=fusion_weights)
    cat_stats: Dict[str, Dict[str, List[float]]] = {}

    def _run_all() -> None:
        for q in queries:
            cat = q["cat"]
            expected = set(q["expected"])
            t0 = time.perf_counter()
            res = tb.tool_search_tracks_hybrid(q["args"])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            returned_ids = [int(t.get("id") or t.get("track_id") or 0) for t in (res.get("tracks") or [])]

            top5 = set(returned_ids[:5])
            top10 = set(returned_ids[:10])
            r5 = len(expected & top5) / max(1, len(expected))
            r10 = len(expected & top10) / max(1, len(expected))
            rr = 0.0
            for rank, tid in enumerate(returned_ids, 1):
                if tid in expected:
                    rr = 1.0 / rank
                    break

            bucket = cat_stats.setdefault(cat, {"r5": [], "r10": [], "mrr": [], "lat": []})
            bucket["r5"].append(r5)
            bucket["r10"].append(r10)
            bucket["mrr"].append(rr)
            bucket["lat"].append(dt_ms)

    if use_real_neural:
        _run_all()
    else:
        with patch.object(ca, "encode_e5_query", side_effect=lambda q: _hash_vec(q, EMBED_DIM)), \
             patch.object(ca, "rerank_candidates", side_effect=lambda q, ps, batch_size=32: np.array([
                 float(np.dot(_hash_vec(q, EMBED_DIM), _hash_vec(p, EMBED_DIM))) for p in ps
             ], dtype=np.float32)), \
             patch.object(ca, "score_acoustic_query", side_effect=lambda q, b: (
                 np.zeros(len(b["corpus"]), dtype=np.float32), {}
             )):
            _run_all()

    summary: Dict[str, Any] = {"weights": fusion_weights, "categories": {}, "overall": {}}
    all_r5, all_r10, all_mrr, all_lat = [], [], [], []
    for cat, vals in sorted(cat_stats.items()):
        summary["categories"][cat] = {
            "count": len(vals["r10"]),
            "recall_5": round(float(np.mean(vals["r5"])), 4),
            "recall_10": round(float(np.mean(vals["r10"])), 4),
            "mrr": round(float(np.mean(vals["mrr"])), 4),
            "lat_mean_ms": round(float(np.mean(vals["lat"])), 2),
            "lat_p95_ms": round(float(np.percentile(vals["lat"], 95)), 2),
        }
        all_r5.extend(vals["r5"])
        all_r10.extend(vals["r10"])
        all_mrr.extend(vals["mrr"])
        all_lat.extend(vals["lat"])

    summary["overall"] = {
        "count": len(all_r10),
        "recall_5": round(float(np.mean(all_r5)), 4),
        "recall_10": round(float(np.mean(all_r10)), 4),
        "mrr": round(float(np.mean(all_mrr)), 4),
        "lat_mean_ms": round(float(np.mean(all_lat)), 2),
        "lat_p95_ms": round(float(np.percentile(all_lat, 95)), 2),
    }
    return summary


def _print_table(summary: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None) -> None:
    print(f"\n{'Categoría':<12} {'N':>3} {'R@5':>8} {'R@10':>8} {'MRR':>8} {'Mean ms':>9} {'P95 ms':>9}")
    print("-" * 64)
    for cat, m in summary["categories"].items():
        print(f"{cat:<12} {m['count']:>3} {m['recall_5']:>8.4f} {m['recall_10']:>8.4f} {m['mrr']:>8.4f} {m['lat_mean_ms']:>9.2f} {m['lat_p95_ms']:>9.2f}")
    ov = summary["overall"]
    print("-" * 64)
    print(f"{'GLOBAL':<12} {ov['count']:>3} {ov['recall_5']:>8.4f} {ov['recall_10']:>8.4f} {ov['mrr']:>8.4f} {ov['lat_mean_ms']:>9.2f} {ov['lat_p95_ms']:>9.2f}")
    if baseline and "overall" in baseline:
        b = baseline["overall"]
        print(
            f"\nDelta vs baseline: R@5 {ov['recall_5']-b['recall_5']:+.4f} | "
            f"R@10 {ov['recall_10']-b['recall_10']:+.4f} | "
            f"MRR {ov['mrr']-b['mrr']:+.4f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark offline de calidad RAG (Recall@5, Recall@10, MRR)")
    parser.add_argument("--w-stanza", type=float, default=ca.DEFAULT_RAG_FUSION_WEIGHTS["w_stanza"])
    parser.add_argument("--w-e5", type=float, default=ca.DEFAULT_RAG_FUSION_WEIGHTS["w_e5"])
    parser.add_argument("--w-bm25", type=float, default=ca.DEFAULT_RAG_FUSION_WEIGHTS["w_bm25"])
    parser.add_argument("--w-lyric-hybrid", type=float, default=ca.DEFAULT_RAG_FUSION_WEIGHTS["w_lyric_hybrid"])
    parser.add_argument("--w-acoustic-hybrid", type=float, default=ca.DEFAULT_RAG_FUSION_WEIGHTS["w_acoustic_hybrid"])
    parser.add_argument("--w-reranker", type=float, default=ca.DEFAULT_RAG_FUSION_WEIGHTS["w_reranker"])
    parser.add_argument("--top-rerank-n", type=int, default=int(ca.DEFAULT_RAG_FUSION_WEIGHTS["top_rerank_n"]))
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument("--neural", action="store_true")
    parser.add_argument("--use-real-db", action="store_true")
    parser.add_argument("--save-baseline", type=str, default="")
    parser.add_argument("--compare-baseline", type=str, default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    weights = {
        "w_stanza": args.w_stanza,
        "w_e5": args.w_e5,
        "w_bm25": args.w_bm25,
        "w_lyric_hybrid": args.w_lyric_hybrid,
        "w_acoustic_hybrid": args.w_acoustic_hybrid,
        "w_reranker": args.w_reranker,
        "top_rerank_n": float(args.top_rerank_n),
        "enable_reranker": 0.0 if args.no_reranker else 1.0,
    }

    if args.use_real_db and DB_PATH.exists():
        # Modo lectura segura (?mode=ro) sobre la biblioteca real para muestrear consultas ancladas
        conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT COUNT(*) AS c FROM tracks WHERE status = 'COMPLETED';").fetchone()
        conn.close()
        print(f"BD real detectada en modo read-only ({int(rows['c'])} pistas COMPLETED). Usando harness determinista para reproducibilidad.")

    with tempfile.TemporaryDirectory() as tmp:
        db_path, bundle, queries = _build_synthetic_fixture(Path(tmp))
        summary = _run_benchmark(db_path, bundle, queries, weights, use_real_neural=args.neural)

    baseline_data = None
    if args.compare_baseline:
        bp = Path(args.compare_baseline)
        if bp.exists():
            baseline_data = json.loads(bp.read_text(encoding="utf-8"))

    _print_table(summary, baseline=baseline_data)

    if args.save_baseline:
        Path(args.save_baseline).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Baseline guardado en {args.save_baseline}")

    if args.self_test:
        ov = summary["overall"]
        assert ov["recall_10"] >= 0.85, f"Recall@10 bajo: {ov['recall_10']}"
        assert ov["mrr"] >= 0.70, f"MRR bajo: {ov['mrr']}"
        print("\n[OK] Self-test RAG benchmark superado.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
