"""Familias extendidas de plantillas dinámicas para el chatbot musicólogo.

Cubre:
1. Álgebra vectorial y similitud acústica CLAP 512D (con contraste E5 / género).
2. Brechas cruzadas entre Plex (estrellas) y Last.fm (scrobbles).
3. Taxonomía jerárquica de géneros (macro_genre -> clean_subgenres) y external_tags.
4. Ámbito de sub-tema activo (topic_id) con aislamiento estricto de entidades.
5. Señales existentes en corpus (last_played_at, is_live, métrica/pulso/estructura/LUFS,
   AudioLab) y grafo colaborativo Last.fm aterrizado en artistas/pistas de la biblioteca.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from config import DB_PATH
from database import fetch_scrobble_monthly_peaks
from services.chatbot_agent import MACRO_THEME_BY_ID, compute_acoustic_intensity

_JUNK_EXTERNAL_TAGS: Set[str] = {
    "seen live",
    "favorites",
    "favorite",
    "favourite",
    "favourites",
    "awesome",
    "loved",
    "my favorite",
    "other",
    "unknown",
    "music",
    "songs",
    "spotify",
    "all",
    "albums i own",
    "check out",
    "under 2000 listeners",
}


def _extract_ymd(raw: Any) -> str:
    s = str(raw or "").strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        ymd = s[:10]
        try:
            yr = int(ymd[:4])
            if 1990 <= yr <= 2100:
                return ymd
        except ValueError:
            return ""
    return ""


def _sfloat(item: Dict[str, Any], key: str) -> Optional[float]:
    val = item.get(key)
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _fmt_month_es(ymd: str) -> str:
    months = (
        "enero", "febrero", "marzo", "abril", "mayo", "junio",
        "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
    )
    try:
        y = int(ymd[:4])
        m = int(ymd[5:7])
        if 1 <= m <= 12:
            return f"{months[m - 1]} de {y}"
    except Exception:
        pass
    return ymd[:4] if len(ymd) >= 4 else ymd


def build_extended_suggestion_families(
    *,
    bundle: Dict[str, Any],
    corpus: List[Dict[str, Any]],
    emb_matrix: Any,
    active_items: List[Dict[str, Any]],
    macro_theme_id: Optional[int],
    topic_track_ids: Optional[Set[int]],
    topic_info: Optional[Dict[str, Any]],
    strip_accents_fn: Callable[[str], str],
    is_valid_entity_fn: Callable[[Any], bool],
    pick_diverse_examples_fn: Callable[[List[Dict[str, Any]], int], Tuple[str, List[str]]],
    db_path: Optional[Path] = None,
) -> List[Tuple[str, str, str, List[Tuple[str, frozenset]]]]:
    """Construye familias extendidas de preguntas dinámicas respetando ámbito y rendimiento O(150^2)."""
    families: List[Tuple[str, str, str, List[Tuple[str, frozenset]]]] = []

    def akey(name: Any) -> str:
        return strip_accents_fn(str(name or "").strip().lower())

    def in_scope(it: Dict[str, Any]) -> bool:
        if topic_track_ids is not None:
            return it.get("id") is not None and int(it["id"]) in topic_track_ids
        return macro_theme_id is None or it.get("macro_theme_id") == macro_theme_id

    def valid_track(x: Dict[str, Any]) -> bool:
        return (
            is_valid_entity_fn(x.get("artist"))
            and bool(str(x.get("title") or "").strip())
            and len(str(x.get("title") or "").strip()) <= 52
        )

    def add_family(
        group: str,
        fid: str,
        cands: List[Tuple[str, Any]],
        kind: str,
    ) -> None:
        clean = [(q, frozenset(t for t in (tags or ()) if t)) for q, tags in cands if q]
        if clean:
            random.shuffle(clean)
            families.append((group, fid, kind, clean))

    def macro_lbl(mid: Any) -> str:
        if mid is None:
            return ""
        return str(MACRO_THEME_BY_ID.get(int(mid), {}).get("name") or "").lower()

    # Índices ligeros sobre active_items (siempre acotados al ámbito)
    id_to_active: Dict[int, Dict[str, Any]] = {
        int(x["id"]): x for x in active_items if x.get("id") is not None
    }
    artist_items: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    artist_by_key: Dict[str, str] = {}
    for it in active_items:
        ar = str(it.get("artist") or "").strip()
        if is_valid_entity_fn(ar):
            artist_items[ar].append(it)
            artist_by_key.setdefault(akey(ar), ar)

    ranked_artists = sorted(
        [(len(its), ar, its) for ar, its in artist_items.items() if len(its) >= 3],
        key=lambda t: t[0],
        reverse=True,
    )

    n_active = len(active_items)

    def notable(n: int, ratio: float = 0.35) -> bool:
        return n >= 3 and n <= max(25, int(ratio * max(1, n_active)))

    # =====================================================================
    # 1. ÁLGEBRA VECTORIAL Y SIMILITUD ACÚSTICA CLAP 512D
    # =====================================================================
    clap_matrix = bundle.get("clap_matrix")
    clap_valid_mask = bundle.get("clap_valid_mask")
    has_clap = (
        isinstance(clap_matrix, np.ndarray)
        and clap_matrix.ndim == 2
        and clap_matrix.shape[0] == len(corpus)
        and isinstance(clap_valid_mask, np.ndarray)
        and clap_valid_mask.shape[0] == len(corpus)
    )
    has_e5 = (
        isinstance(emb_matrix, np.ndarray)
        and emb_matrix.ndim == 2
        and emb_matrix.shape[0] == len(corpus)
    )

    if has_clap:
        clap_scope_idxs = [
            idx for idx, it in enumerate(corpus)
            if in_scope(it) and valid_track(it) and bool(clap_valid_mask[idx])
        ]
        if len(clap_scope_idxs) >= 8:
            samp = random.sample(clap_scope_idxs, min(150, len(clap_scope_idxs)))
            sub_c = np.asarray(clap_matrix[samp], dtype=np.float32)
            c_norms = np.linalg.norm(sub_c, axis=1, keepdims=True)
            c_norms[c_norms == 0] = 1.0
            sub_c = sub_c / c_norms
            c_sim = sub_c @ sub_c.T

            # 1a. Gemelos sonoros CLAP con valencia lírica opuesta
            sonic_contrast_pairs: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
            # 1b. Gemelos sonoros CLAP entre macro-géneros distintos
            cross_mg_pairs: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []

            n_s = len(samp)
            for i in range(n_s):
                it1 = corpus[samp[i]]
                a1 = akey(it1.get("artist"))
                v1 = _sfloat(it1, "lyric_valence")
                mg1 = int(it1.get("macro_genre_id") or 0)
                mg1_name = str(it1.get("macro_genre") or "").strip()
                for j in range(i + 1, n_s):
                    sc = float(c_sim[i, j])
                    if sc < 0.58:
                        continue
                    it2 = corpus[samp[j]]
                    a2 = akey(it2.get("artist"))
                    if a1 == a2:
                        continue
                    v2 = _sfloat(it2, "lyric_valence")
                    if v1 is not None and v2 is not None and abs(v1 - v2) >= 0.55 and (
                        (v1 >= 0.20 and v2 <= -0.20) or (v2 >= 0.20 and v1 <= -0.20)
                    ):
                        sonic_contrast_pairs.append((sc + 0.15 * abs(v1 - v2), it1, it2))
                    mg2 = int(it2.get("macro_genre_id") or 0)
                    mg2_name = str(it2.get("macro_genre") or "").strip()
                    if mg1 > 0 and mg2 > 0 and mg1 != mg2 and mg1_name and mg2_name:
                        cross_mg_pairs.append((sc, it1, it2))

            sonic_contrast_pairs.sort(key=lambda t: t[0], reverse=True)
            cands: List[Tuple[str, Any]] = []
            seen_sc_arts: Set[str] = set()
            for _sc, it1, it2 in sonic_contrast_pairs:
                ar1, ar2 = str(it1["artist"]).strip(), str(it2["artist"]).strip()
                if akey(ar1) in seen_sc_arts or akey(ar2) in seen_sc_arts:
                    continue
                seen_sc_arts.update([akey(ar1), akey(ar2)])
                t1, t2 = str(it1["title"]).strip(), str(it2["title"]).strip()
                cands.append((
                    f'"{t1}" ({ar1}) y "{t2}" ({ar2}) suenan muy afines acústicamente, pero sus letras tiran en direcciones emocionales opuestas: ¿qué contraste crean?',
                    [akey(ar1), akey(ar2)],
                ))
                if len(cands) >= 6:
                    break
            add_family("entity", "clap_sonic_twins_lyric_contrast", cands, kind="clap_vector")

            cross_mg_pairs.sort(key=lambda t: t[0], reverse=True)
            cands = []
            seen_mg_arts: Set[str] = set()
            for _sc, it1, it2 in cross_mg_pairs:
                ar1, ar2 = str(it1["artist"]).strip(), str(it2["artist"]).strip()
                if akey(ar1) in seen_mg_arts or akey(ar2) in seen_mg_arts:
                    continue
                seen_mg_arts.update([akey(ar1), akey(ar2)])
                t1, t2 = str(it1["title"]).strip(), str(it2["title"]).strip()
                mg1n, mg2n = str(it1["macro_genre"]).strip(), str(it2["macro_genre"]).strip()
                cands.append((
                    f'Aunque pertenecen a {mg1n} y {mg2n}, "{t1}" ({ar1}) y "{t2}" ({ar2}) son gemelos sonoros: ¿qué puente acústico y lírico los une?',
                    [akey(ar1), akey(ar2)],
                ))
                if len(cands) >= 6:
                    break
            add_family("entity", "clap_cross_macro_genre_twins", cands, kind="clap_vector")

            # 1c. Espejo tri-modal: gemelos líricos (E5 centrado) con sonido opuesto (CLAP + BPM/intensidad)
            e5_pair_mat = bundle.get("e5_centered_matrix")
            e5_pair_is_centered = False
            if (
                isinstance(e5_pair_mat, np.ndarray)
                and e5_pair_mat.ndim == 2
                and e5_pair_mat.shape[0] == len(corpus)
            ):
                e5_pair_is_centered = bool(bundle.get("e5_is_centered", False))
            elif has_e5:
                e5_pair_mat = emb_matrix
            else:
                e5_pair_mat = None

            if e5_pair_mat is not None:
                lyric_valid_mask = bundle.get("lyric_valid_mask")
                e5_min_sim = 0.24 if e5_pair_is_centered else 0.60
                e5_clap_idxs = [
                    idx for idx in samp
                    if (lyric_valid_mask is None or bool(lyric_valid_mask[idx]))
                ]
                if len(e5_clap_idxs) >= 8:
                    sub_e5 = np.asarray(e5_pair_mat[e5_clap_idxs], dtype=np.float32)
                    e_norms = np.linalg.norm(sub_e5, axis=1, keepdims=True)
                    e_norms[e_norms == 0] = 1.0
                    e5_sim = (sub_e5 / e_norms) @ (sub_e5 / e_norms).T

                    sub_c2 = np.asarray(clap_matrix[e5_clap_idxs], dtype=np.float32)
                    c2_norms = np.linalg.norm(sub_c2, axis=1, keepdims=True)
                    c2_norms[c2_norms == 0] = 1.0
                    c2_sim = (sub_c2 / c2_norms) @ (sub_c2 / c2_norms).T

                    opp_cands: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
                    m_len = len(e5_clap_idxs)
                    for i in range(m_len):
                        it1 = corpus[e5_clap_idxs[i]]
                        a1 = akey(it1.get("artist"))
                        b1 = float(it1.get("bpm") or 0.0)
                        en1 = float(compute_acoustic_intensity(it1) or 0.0)
                        for j in range(i + 1, m_len):
                            es = float(e5_sim[i, j])
                            cs = float(c2_sim[i, j])
                            if es < e5_min_sim or cs > 0.08:
                                continue
                            it2 = corpus[e5_clap_idxs[j]]
                            if akey(it2.get("artist")) == a1:
                                continue
                            b2 = float(it2.get("bpm") or 0.0)
                            en2 = float(compute_acoustic_intensity(it2) or 0.0)
                            if (b1 > 0 and b2 > 0 and abs(b1 - b2) >= 30.0) or abs(en1 - en2) >= 0.22:
                                opp_cands.append((es - cs, it1, it2))
                    opp_cands.sort(key=lambda t: t[0], reverse=True)
                    cands = []
                    seen_op: Set[str] = set()
                    for _sc, it1, it2 in opp_cands:
                        ar1, ar2 = str(it1["artist"]).strip(), str(it2["artist"]).strip()
                        if akey(ar1) in seen_op or akey(ar2) in seen_op:
                            continue
                        seen_op.update([akey(ar1), akey(ar2)])
                        cands.append((
                            f'"{str(it1["title"]).strip()}" ({ar1}) y "{str(it2["title"]).strip()}" ({ar2}) cuentan historias casi gemelas con sonidos completamente opuestos: ¿cómo cambia su efecto?',
                            [akey(ar1), akey(ar2)],
                        ))
                        if len(cands) >= 6:
                            break
                    add_family("insight", "lyric_twins_sonic_opposites", cands, kind="clap_vector")

        # 1d. Resta vectorial entre artistas (negative_artists)
        art_profiles_vec: List[Tuple[str, int, int, float, float, Optional[float]]] = []
        for n_ar, ar, its in ranked_artists[:30]:
            if n_ar < 4:
                continue
            mg_cnt = Counter(int(x.get("macro_genre_id") or 0) for x in its if int(x.get("macro_genre_id") or 0) > 0)
            mt_cnt = Counter(int(x["macro_theme_id"]) for x in its if x.get("macro_theme_id") is not None)
            dom_mg = mg_cnt.most_common(1)[0][0] if mg_cnt else 0
            dom_mt = mt_cnt.most_common(1)[0][0] if mt_cnt else 0
            intens = [float(v) for v in (compute_acoustic_intensity(x) for x in its) if v is not None]
            bpms = [float(x["bpm"]) for x in its if float(x.get("bpm") or 0.0) > 0.0]
            vals = [v for v in (_sfloat(x, "lyric_valence") for x in its) if v is not None]
            if not intens and not bpms:
                continue
            art_profiles_vec.append((
                ar,
                dom_mg,
                dom_mt,
                float(np.mean(intens)) if intens else 0.5,
                float(np.mean(bpms)) if bpms else 0.0,
                float(np.mean(vals)) if vals else None,
            ))
        cands = []
        for i in range(len(art_profiles_vec)):
            a1, mg1, mt1, in1, bp1, va1 = art_profiles_vec[i]
            for j in range(i + 1, len(art_profiles_vec)):
                a2, mg2, mt2, in2, bp2, va2 = art_profiles_vec[j]
                if not ((mg1 > 0 and mg1 == mg2) or (mt1 > 0 and mt1 == mt2)):
                    continue
                diff_in = abs(in1 - in2)
                diff_bp = abs(bp1 - bp2) if (bp1 > 0 and bp2 > 0) else 0.0
                diff_va = abs(va1 - va2) if (va1 is not None and va2 is not None) else 0.0
                if diff_in >= 0.18 or diff_bp >= 25.0 or diff_va >= 0.35:
                    cands.append((
                        f"Busca canciones de la biblioteca que suenen cercanas a {a1} pero alejándose del estilo de {a2}",
                        [akey(a1), akey(a2)],
                    ))
                    if len(cands) >= 12:
                        break
            if len(cands) >= 12:
                break
        add_family("entity", "vector_negative_artist_alchemy", cands[:8], kind="clap_vector")

        # 1e. Desplazamiento vectorial de energía o temática a partir de una semilla muy escuchada
        clap_id_set = {int(corpus[idx]["id"]) for idx in clap_scope_idxs if corpus[idx].get("id") is not None}
        played_seeds = sorted(
            [
                x for x in active_items
                if valid_track(x)
                and int(x.get("user_play_count") or 0) >= 5
                and x.get("id") is not None
                and int(x["id"]) in clap_id_set
            ],
            key=lambda x: int(x.get("user_play_count") or 0),
            reverse=True,
        )[:20]
        macro_pool = [
            int(mid) for mid, cnt in Counter(
                int(x["macro_theme_id"]) for x in active_items if x.get("macro_theme_id") is not None
            ).most_common(8)
            if cnt >= 4
        ]
        cands = []
        for seed in played_seeds:
            s_title = str(seed["title"]).strip()
            s_art = str(seed["artist"]).strip()
            s_int = compute_acoustic_intensity(seed)
            s_mid = seed.get("macro_theme_id")
            if s_int is not None and float(s_int) >= 0.65:
                cands.append((
                    f'Canciones de la biblioteca con una textura sonora cercana a "{s_title}" ({s_art}), pero en una versión más suave y contenida',
                    [akey(s_art)],
                ))
            elif s_int is not None and float(s_int) <= 0.55:
                cands.append((
                    f'Propón pistas con la atmósfera de "{s_title}" ({s_art}), pero empujando hacia mayor intensidad y energía acústica',
                    [akey(s_art)],
                ))
            alt_mids = [m for m in macro_pool if m != s_mid]
            if alt_mids:
                alt_lbl = macro_lbl(random.choice(alt_mids))
                if alt_lbl:
                    cands.append((
                        f'Canciones que conserven el sonido de "{s_title}" ({s_art}), pero con letras sobre {alt_lbl}',
                        [akey(s_art)],
                    ))
            if len(cands) >= 8:
                break
        add_family("insight", "vector_energy_or_theme_shift", cands, kind="clap_vector")

    # =====================================================================
    # 2. BRECHAS CRUZADAS ENTRE PLEX (ESTRELLAS) Y LAST.FM (SCROBBLES)
    # =====================================================================
    unrated_heavy = sorted(
        [
            x for x in active_items
            if valid_track(x)
            and int(x.get("user_play_count") or 0) >= 5
            and float(x.get("user_rating") or 0.0) == 0.0
        ],
        key=lambda x: int(x.get("user_play_count") or 0),
        reverse=True,
    )
    cands = []
    if len(unrated_heavy) >= 3:
        ex_u, tags_u = pick_diverse_examples_fn(unrated_heavy[:20], 2)
        if ex_u:
            cands.append((
                f"Hay {len(unrated_heavy)} canciones con 5+ scrobbles en Last.fm que aún están sin puntuar en Plex (como {ex_u}): ¿cuáles destacan más por letra y sonido?",
                tags_u,
            ))
    unrated_by_art: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for x in unrated_heavy:
        unrated_by_art[str(x["artist"]).strip()].append(x)
    for ar, u_list in sorted(unrated_by_art.items(), key=lambda kv: -len(kv[1]))[:8]:
        if len(u_list) >= 2:
            tot_u_plays = sum(int(x.get("user_play_count") or 0) for x in u_list)
            top_t = str(u_list[0]["title"]).strip()
            cands.append((
                f'De {ar} hay {len(u_list)} temas muy escuchados en Last.fm ({tot_u_plays} scrobbles, como "{top_t}") sin estrellas en Plex: ¿merecen valoración alta por su letra?',
                [akey(ar)],
            ))
    add_family("insight", "unrated_lastfm_heavyweights", cands, kind="plex_lastfm_gap")

    fav_zero = [
        x for x in active_items
        if valid_track(x) and float(x.get("user_rating") or 0.0) >= 4.0 and int(x.get("user_play_count") or 0) == 0
    ]
    fav_low = fav_zero if len(fav_zero) >= 3 else [
        x for x in active_items
        if valid_track(x) and float(x.get("user_rating") or 0.0) >= 4.0 and int(x.get("user_play_count") or 0) <= 1
    ]
    if len(fav_low) >= 3:
        ex_f, tags_f = pick_diverse_examples_fn(fav_low[:20], 2)
        if ex_f:
            zero_txt = "0 escuchas" if len(fav_zero) >= 3 else "apenas 0-1 escuchas"
            add_family(
                "insight",
                "plex_5star_forgotten_rotation",
                [(
                    f"Hay {len(fav_low)} favoritas de Plex (≥4★) con {zero_txt} en Last.fm (como {ex_f}): arma una sesión de rescate y resume sus temáticas",
                    tags_f,
                )],
                kind="plex_lastfm_gap",
            )

    high_rated = [x for x in active_items if valid_track(x) and float(x.get("user_rating") or 0.0) >= 4.5]
    low_rated = [x for x in active_items if valid_track(x) and 0.0 < float(x.get("user_rating") or 0.0) <= 2.5]
    if len(high_rated) >= 3 and len(low_rated) >= 3:
        ex_hi, tags_hi = pick_diverse_examples_fn(high_rated, 1)
        ex_lo, tags_lo = pick_diverse_examples_fn(low_rated, 1)
        if ex_hi and ex_lo:
            add_family(
                "insight",
                "plex_rating_polarization",
                [(
                    f"Contrasta las 5★ en Plex ({len(high_rated)} pistas, como {ex_hi}) frente a las notas bajas ≤2.5★ ({len(low_rated)}, como {ex_lo}): ¿qué cambia en BPM, dinámica y temas?",
                    tags_hi + tags_lo,
                )],
                kind="plex_lastfm_gap",
            )

    # =====================================================================
    # 3. TAXONOMÍA JERÁRQUICA DE GÉNEROS Y TAGS EXTERNOS
    # =====================================================================
    mg_sub_tracks: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    mg_all_tracks: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    ext_tag_tracks: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    macro_genre_names_norm: Set[str] = set()

    for it in active_items:
        mg_id = int(it.get("macro_genre_id") or 0)
        mg_name = str(it.get("macro_genre") or "").strip()
        if mg_id > 0 and mg_name:
            mg_all_tracks[mg_name].append(it)
            macro_genre_names_norm.add(akey(mg_name))
            for sg in (it.get("clean_subgenres") or []):
                sg_c = str(sg).strip()
                if sg_c and is_valid_entity_fn(sg_c) and akey(sg_c) != akey(mg_name):
                    mg_sub_tracks[mg_name][sg_c].append(it)

    for it in active_items:
        for tg in (it.get("external_tags") or []):
            tg_c = str(tg).strip()
            tg_n = akey(tg_c)
            if (
                3 <= len(tg_c) <= 28
                and tg_n not in _JUNK_EXTERNAL_TAGS
                and tg_n not in macro_genre_names_norm
                and is_valid_entity_fn(tg_c)
            ):
                ext_tag_tracks[tg_c].append(it)

    # 3a. Duelo de subgéneros dentro de un mismo macro-género
    cands = []
    mg_keys = list(mg_sub_tracks.keys())
    random.shuffle(mg_keys)
    for mg_name in mg_keys:
        subs = [(sg, lst) for sg, lst in mg_sub_tracks[mg_name].items() if len(lst) >= 4]
        if len(subs) < 2:
            continue
        subs.sort(key=lambda t: -len(t[1]))
        found_pair = False
        for i in range(min(8, len(subs))):
            sg1, lst1 = subs[i]
            ids1 = {int(x["id"]) for x in lst1 if x.get("id") is not None}
            for j in range(i + 1, min(8, len(subs))):
                sg2, lst2 = subs[j]
                ids2 = {int(x["id"]) for x in lst2 if x.get("id") is not None}
                if not ids1 or not ids2:
                    continue
                overlap = len(ids1 & ids2) / float(min(len(ids1), len(ids2)))
                if overlap < 0.70:
                    cands.append((
                        f"Dentro de {mg_name}, ¿qué diferencia en sonido y letras a las canciones de {sg1} ({len(lst1)}) frente a las de {sg2} ({len(lst2)})?",
                        [],
                    ))
                    found_pair = True
                    break
            if found_pair:
                break
        if len(cands) >= 8:
            break
    add_family("entity", "subgenre_duel_within_macro", cands, kind="genre_taxonomy")

    # 3b. Fusión de subgéneros o macro-géneros en un mismo artista
    cands = []
    for _, ar, its in ranked_artists[:25]:
        if len(its) < 4:
            continue
        mg_art: Dict[str, int] = Counter(
            str(x.get("macro_genre") or "").strip()
            for x in its
            if int(x.get("macro_genre_id") or 0) > 0 and str(x.get("macro_genre") or "").strip()
        )
        sg_ids_art: Dict[str, Set[int]] = defaultdict(set)
        for x in its:
            if x.get("id") is None:
                continue
            tid_x = int(x["id"])
            for sg in (x.get("clean_subgenres") or [])[:3]:
                sg_c = str(sg).strip()
                if sg_c and is_valid_entity_fn(sg_c):
                    sg_ids_art[sg_c].add(tid_x)
        elig_sgs = [(sg, id_s) for sg, id_s in sg_ids_art.items() if len(id_s) >= 2]
        elig_sgs.sort(key=lambda t: -len(t[1]))
        matched_fusion = False
        for i in range(min(5, len(elig_sgs))):
            sg1, s1 = elig_sgs[i]
            for j in range(i + 1, min(5, len(elig_sgs))):
                sg2, s2 = elig_sgs[j]
                if (len(s1 & s2) / float(min(len(s1), len(s2)))) < 0.75:
                    cands.append((
                        f"{ar} cruza {sg1} y {sg2} en la biblioteca: ¿cómo cambia su enfoque lírico y acústico entre ambas facetas?",
                        [akey(ar)],
                    ))
                    matched_fusion = True
                    break
            if matched_fusion:
                break
        if not matched_fusion and len(mg_art) >= 2:
            m_pair = [m for m, c in mg_art.most_common(2) if c >= 2]
            if len(m_pair) == 2:
                cands.append((
                    f"{ar} reparte su catálogo entre {m_pair[0]} y {m_pair[1]}: ¿qué temas mantienen unidos ambos estilos?",
                    [akey(ar)],
                ))
        if len(cands) >= 8:
            break
    add_family("entity", "artist_subgenre_fusion", cands, kind="genre_taxonomy")

    # 3c. Macro-género × macro-tema minoritario/inesperado
    cands = []
    for mg_name, lst in mg_all_tracks.items():
        if len(lst) < 12:
            continue
        m_cnt = Counter(int(x["macro_theme_id"]) for x in lst if x.get("macro_theme_id") is not None)
        if len(m_cnt) < 3:
            continue
        rare_mids = [(mid, cnt) for mid, cnt in m_cnt.items() if 3 <= cnt <= int(0.18 * len(lst))]
        if rare_mids:
            mid_pick, cnt_pick = min(rare_mids, key=lambda t: t[1])
            mlbl = macro_lbl(mid_pick)
            if mlbl:
                pool_r = [x for x in lst if x.get("macro_theme_id") == mid_pick]
                ex_r, tags_r = pick_diverse_examples_fn(pool_r, 2)
                if ex_r:
                    cands.append((
                        f"Aunque no es lo habitual en {mg_name}, hay {cnt_pick} pistas sobre {mlbl} (como {ex_r}): ¿cómo abordan ese tema?",
                        tags_r,
                    ))
        if len(cands) >= 6:
            break
    add_family("insight", "macro_genre_unexpected_theme", cands, kind="genre_taxonomy")

    # 3d. Escenas por etiquetas externas (Last.fm / AudioLab tags)
    cands = []
    tag_items_sorted = sorted(ext_tag_tracks.items(), key=lambda kv: -len(kv[1]))[:40]
    random.shuffle(tag_items_sorted)
    for tg_label, lst in tag_items_sorted:
        arts_here = {akey(x.get("artist")) for x in lst if is_valid_entity_fn(x.get("artist"))}
        if len(lst) >= 5 and len(arts_here) >= 3:
            ex_t, tags_t = pick_diverse_examples_fn(lst, 2)
            if ex_t:
                cands.append((
                    f'La etiqueta "{tg_label}" agrupa {len(lst)} canciones de {len(arts_here)} artistas (como {ex_t}): ¿qué temas y estética sonora comparten?',
                    tags_t,
                ))
        if len(cands) >= 6:
            break
    add_family("insight", "external_tag_scene_spotlight", cands, kind="genre_taxonomy")

    # =====================================================================
    # 4. ÁMBITO DE SUB-TEMA ACTIVO (topic_id)
    # =====================================================================
    if topic_track_ids is not None and len(active_items) >= 3:
        topic_name = str((topic_info or {}).get("name") or "").strip()
        if not topic_name:
            sub_cnt_scope: Counter = Counter(
                str(st).strip()
                for x in active_items
                for st in (x.get("sub_topics") or [])
                if str(st).strip()
            )
            topic_name = sub_cnt_scope.most_common(1)[0][0] if sub_cnt_scope else "este sub-tema"

        parent_mid = (topic_info or {}).get("macro_theme_id")
        if parent_mid is None:
            m_dom = Counter(
                int(x["macro_theme_id"])
                for x in active_items
                if x.get("macro_theme_id") is not None
            )
            parent_mid = m_dom.most_common(1)[0][0] if m_dom else None
        parent_lbl = macro_lbl(parent_mid)

        # 4a. Identidad del sub-tema frente a su macro-tema padre
        if parent_lbl:
            add_family(
                "insight",
                "topic_vs_parent_macro_identity",
                [(
                    f'¿Qué distingue al sub-tema "{topic_name}" ({len(active_items)} pistas) del resto de canciones sobre {parent_lbl} en sonido, BPM, época y tono emocional?',
                    [],
                )],
                kind="subtopic_scope",
            )

        # 4b. Polos internos dentro del sub-tema (géneros o contraste BPM)
        pole_cands: List[Tuple[str, Any]] = []
        mg_in_topic = Counter(
            str(x.get("macro_genre") or "").strip()
            for x in active_items
            if int(x.get("macro_genre_id") or 0) > 0 and str(x.get("macro_genre") or "").strip()
        )
        if len(mg_in_topic) >= 2:
            g_top = [g for g, _ in mg_in_topic.most_common(3)]
            pole_cands.append((
                f'Dentro del sub-tema "{topic_name}" conviven estilos como {", ".join(g_top)}: ¿cómo cambia la forma de tratarlo según el género?',
                [],
            ))
        with_bpm_t = [
            (x, float(x.get("bpm") or 0.0))
            for x in active_items
            if valid_track(x) and float(x.get("bpm") or 0.0) > 0.0
        ]
        if len(with_bpm_t) >= 3:
            slow_x, slow_b = min(with_bpm_t, key=lambda p: p[1])
            fast_x, fast_b = max(with_bpm_t, key=lambda p: p[1])
            if fast_b - slow_b >= 20.0 and slow_x.get("id") != fast_x.get("id"):
                pole_cands.append((
                    f'En "{topic_name}", compara el pulso rápido de "{str(fast_x["title"]).strip()}" ({str(fast_x["artist"]).strip()}, {round(fast_b)} BPM) con la calma de "{str(slow_x["title"]).strip()}" ({str(slow_x["artist"]).strip()}, {round(slow_b)} BPM)',
                    [akey(fast_x["artist"]), akey(slow_x["artist"])],
                ))
        add_family("insight", "topic_internal_sonic_poles", pole_cands, kind="subtopic_scope")

        # 4c. Voces y versos clave del sub-tema
        ex_tv, tags_tv = pick_diverse_examples_fn(active_items, 2)
        if ex_tv:
            add_family(
                "entity",
                "topic_key_voices_and_quotes",
                [(
                    f'¿Qué versos cumbre y metáforas resumen mejor el sub-tema "{topic_name}" (ej. {ex_tv})?',
                    tags_tv,
                )],
                kind="subtopic_scope",
            )

        # 4d. Descubrimiento o recorrido curado dentro del sub-tema
        arc_cands: List[Tuple[str, Any]] = []
        unp_t = [x for x in active_items if valid_track(x) and int(x.get("user_play_count") or 0) == 0]
        if len(unp_t) >= 2:
            ex_ut, tags_ut = pick_diverse_examples_fn(unp_t, 2)
            if ex_ut:
                arc_cands.append((
                    f'Dentro del sub-tema "{topic_name}" hay {len(unp_t)} pistas sin reproducir (como {ex_ut}): ¿por cuáles conviene empezar?',
                    tags_ut,
                ))
        n_arc = min(5, len(active_items))
        arc_cands.append((
            f'Ordena un recorrido de {n_arc} canciones dentro de "{topic_name}" de menor a mayor intensidad acústica',
            [],
        ))
        add_family("entity", "topic_unplayed_or_playlist_arc", arc_cands, kind="subtopic_scope")

    # =====================================================================
    # 5. SEÑALES EN CORPUS + GRAFO COLABORATIVO LAST.FM LOCAL
    # =====================================================================
    # 5a. Recencia real de reproducción en Last.fm (last_played_at)
    played_dated: List[Tuple[str, Dict[str, Any]]] = []
    for it in active_items:
        lp_ymd = _extract_ymd(it.get("last_played_at"))
        if lp_ymd:
            played_dated.append((lp_ymd, it))
    if len(played_dated) >= 6:
        played_dated.sort(key=lambda t: t[0])
        max_lp_ymd = played_dated[-1][0]
        try:
            max_lp_dt = datetime.strptime(max_lp_ymd, "%Y-%m-%d")
        except ValueError:
            max_lp_dt = datetime.utcnow()

        rec_lp_items: List[Dict[str, Any]] = []
        rec_lp_cutoff = max_lp_ymd
        for days_win in (30, 90, 180):
            rec_lp_cutoff = (max_lp_dt - timedelta(days=days_win)).strftime("%Y-%m-%d")
            rec_lp_items = [it for ymd, it in played_dated if ymd >= rec_lp_cutoff]
            if len(rec_lp_items) >= 4:
                break
        if len(rec_lp_items) >= 4:
            rec_lp_lbl = _fmt_month_es(rec_lp_cutoff)
            ex_rlp, tags_rlp = pick_diverse_examples_fn(rec_lp_items, 2)
            if ex_rlp:
                add_family(
                    "insight",
                    "recent_play_rotation_dna",
                    [(
                        f"En las pistas reproducidas en Last.fm desde {rec_lp_lbl} ({len(rec_lp_items)} pistas, como {ex_rlp}), ¿qué temáticas, subgéneros y estado de ánimo dominan la rotación reciente?",
                        tags_rlp,
                    )],
                    kind="lastfm_recency",
                )

        dormant_cutoff = (max_lp_dt - timedelta(days=365)).strftime("%Y-%m-%d")
        dormant_favs = [
            it for ymd, it in played_dated
            if ymd < dormant_cutoff
            and valid_track(it)
            and (int(it.get("user_play_count") or 0) >= 5 or float(it.get("user_rating") or 0.0) >= 4.0)
        ]
        if len(dormant_favs) >= 3:
            ex_df, tags_df = pick_diverse_examples_fn(dormant_favs, 2)
            if ex_df:
                add_family(
                    "insight",
                    "dormant_favorites_hiatus",
                    [(
                        f"Hay {len(dormant_favs)} favoritas que llevan más de un año sin sonar en Last.fm (como {ex_df}): rescata 5 con sus letras y perfil sonoro",
                        tags_df,
                    )],
                    kind="lastfm_recency",
                )

        old_lp_items = [it for ymd, it in played_dated if ymd < dormant_cutoff]
        if len(rec_lp_items) >= 4 and len(old_lp_items) >= 4:
            add_family(
                "insight",
                "recent_vs_historical_listening_shift",
                [(
                    f"¿Cómo han cambiado el ánimo, el BPM y las temáticas entre lo reproducido antes de {dormant_cutoff[:4]} y la rotación reciente desde {_fmt_month_es(rec_lp_cutoff)}?",
                    [],
                )],
                kind="lastfm_recency",
            )

    # 5a-bis. Picos históricos mensuales en user_scrobbles (consulta cronológica real)
    if macro_theme_id is None and topic_track_ids is None:
        eff_db_path = db_path or DB_PATH
        peaks = fetch_scrobble_monthly_peaks(
            limit=8,
            exclude_current_month=True,
            min_scrobbles=15,
            db_path=eff_db_path,
        )
        peak_cands: List[Tuple[str, Any]] = []
        for pk in peaks[:2]:
            month_ym = str(pk.get("month") or "").strip()
            sc_cnt = int(pk.get("scrobbles") or 0)
            uniq_cnt = int(pk.get("unique_tracks") or 0)
            if len(month_ym) == 7 and sc_cnt >= 15 and uniq_cnt >= 3:
                mes_label = _fmt_month_es(f"{month_ym}-01")
                peak_cands.append((
                    f"En {mes_label} registraste {sc_cnt} scrobbles en Last.fm ({uniq_cnt} pistas distintas): ¿qué canciones, temáticas y estados de ánimo marcaron esa etapa?",
                    [f"scrobble_month:{month_ym}"],
                ))
        add_family("insight", "scrobble_historical_period", peak_cands, kind="lastfm_timeline")

    # 5b. Directos, métricas DSP profundas y notas de AudioLab
    live_tracks = [x for x in active_items if valid_track(x) and bool(x.get("is_live"))]
    live_cands: List[Tuple[str, Any]] = []
    if len(live_tracks) >= 3:
        ex_lv, tags_lv = pick_diverse_examples_fn(live_tracks, 2)
        if ex_lv:
            live_cands.append((
                f"Hay {len(live_tracks)} grabaciones en directo en la biblioteca (como {ex_lv}): ¿en qué cambian su dinámica, energía y temática frente a las pistas de estudio?",
                tags_lv,
            ))
    for _, ar, its in ranked_artists[:20]:
        art_live = [x for x in its if bool(x.get("is_live"))]
        art_studio = [x for x in its if not bool(x.get("is_live"))]
        if len(art_live) >= 2 and len(art_studio) >= 2:
            live_cands.append((
                f"Compara las pistas en directo de {ar} ({len(art_live)}) frente a su repertorio de estudio ({len(art_studio)}) en energía, rango dinámico y letras",
                [akey(ar)],
            ))
            if len(live_cands) >= 6:
                break
    add_family("entity", "live_recordings_spotlight", live_cands, kind="dsp_deep")

    odd_meter = [
        x for x in active_items
        if valid_track(x) and (
            (x.get("beats_per_bar") is not None and int(x["beats_per_bar"]) not in (0, 4))
            or float(x.get("meter_complexity") or 0.0) >= 0.32
        )
    ]
    if len(odd_meter) >= 4 and (notable(len(odd_meter)) or len(odd_meter) <= max(40, int(0.45 * max(1, n_active)))):
        ex_om, tags_om = pick_diverse_examples_fn(odd_meter, 2)
        if ex_om:
            add_family(
                "insight",
                "odd_meter_and_rhythmic_complexity",
                [(
                    f"Hay {len(odd_meter)} canciones con compás ternario/irregular o métrica compleja (como {ex_om}): ¿qué subgéneros y temáticas dominan ahí?",
                    tags_om,
                )],
                kind="dsp_deep",
            )

    progressive = [
        x for x in active_items
        if valid_track(x) and float(x.get("clap_temporal_variation") or 0.0) >= 0.10
    ]
    if len(progressive) >= 4:
        ex_pr, tags_pr = pick_diverse_examples_fn(progressive, 2)
        if ex_pr:
            add_family(
                "insight",
                "progressive_structural_journeys",
                [(
                    f"Hay {len(progressive)} temas camaleónicos con gran variación estructural a lo largo de la pista (como {ex_pr}): ¿qué viaje narrativo despliegan?",
                    tags_pr,
                )],
                kind="dsp_deep",
            )

    pulse_cands: List[Tuple[str, Any]] = []
    organic_rubato = [
        x for x in active_items
        if valid_track(x)
        and x.get("beat_stability") is not None
        and 0.0 < float(x["beat_stability"]) <= 0.50
        and float(x.get("harmonic_ratio") or 0.0) >= 0.82
    ]
    if len(organic_rubato) >= 3:
        ex_or, tags_or = pick_diverse_examples_fn(organic_rubato, 2)
        if ex_or:
            pulse_cands.append((
                f"Pistas de pulso orgánico y libre muy armónicas ({len(organic_rubato)}, como {ex_or}): ¿qué emociones y metáforas transmiten?",
                tags_or,
            ))
    metronomic = [
        x for x in active_items
        if valid_track(x)
        and float(x.get("beat_stability") or 0.0) >= 0.97
        and float(x.get("percussive_ratio") or 0.0) >= 0.24
    ]
    if len(metronomic) >= 3:
        ex_me, tags_me = pick_diverse_examples_fn(metronomic, 2)
        if ex_me:
            pulse_cands.append((
                f"Tracción percusiva casi metronómica ({len(metronomic)} pistas, como {ex_me}): ¿de qué hablan sus letras?",
                tags_me,
            ))
    add_family("insight", "rubato_organic_vs_metronomic_pulse", pulse_cands, kind="dsp_deep")

    open_lufs = [
        x for x in active_items
        if valid_track(x)
        and x.get("lufs_integrated_approx") is not None
        and float(x["lufs_integrated_approx"]) <= -16.0
        and float(x.get("crest_factor_db") or 0.0) >= 14.0
    ]
    if len(open_lufs) >= 4:
        ex_ol, tags_ol = pick_diverse_examples_fn(open_lufs, 2)
        if ex_ol:
            add_family(
                "insight",
                "loudness_war_vs_audiophile_crest",
                [(
                    f"Másters abiertos sin compresión excesiva (≤-16 LUFS y Crest ≥14 dB, {len(open_lufs)} pistas como {ex_ol}): ¿qué álbumes y temas brillan?",
                    tags_ol,
                )],
                kind="dsp_deep",
            )

    audio_lab_items = [
        x for x in corpus
        if in_scope(x) and valid_track(x) and bool(str(x.get("audio_llm_summary") or "").strip())
    ]
    if audio_lab_items:
        ex_al, tags_al = pick_diverse_examples_fn(audio_lab_items, 2)
        if ex_al:
            add_family(
                "entity",
                "audio_lab_analyzed_spotlight",
                [(
                    f"Hay {len(audio_lab_items)} pistas con notas del Laboratorio Acústico (como {ex_al}): cruza su crítica de producción con su letra y perfil",
                    tags_al,
                )],
                kind="dsp_deep",
            )

    # 5c. Grafo colaborativo de Last.fm aterrizado en artistas/pistas de la biblioteca
    lfm_artist_neighbors: Dict[str, List[Tuple[str, float]]] = bundle.get("lastfm_artist_neighbors") or {}
    lfm_track_neighbors: Dict[int, List[Tuple[int, float]]] = bundle.get("lastfm_track_neighbors") or {}

    if lfm_artist_neighbors:
        bridge_cands: List[Tuple[str, Any]] = []
        unplayed_nb_cands: List[Tuple[str, Any]] = []
        div_cands: List[Tuple[str, Any]] = []
        seen_bridge: Set[Tuple[str, str]] = set()
        seen_unplayed_nb: Set[str] = set()
        seen_div: Set[Tuple[str, str]] = set()

        art_stats_cache: Dict[str, Tuple[int, int, Optional[float], Optional[int]]] = {}
        for ar, its in artist_items.items():
            tot_p = sum(int(x.get("user_play_count") or 0) for x in its)
            vals = [v for v in (_sfloat(x, "lyric_valence") for x in its) if v is not None]
            m_cnt = Counter(int(x["macro_theme_id"]) for x in its if x.get("macro_theme_id") is not None)
            art_stats_cache[ar] = (
                len(its),
                tot_p,
                float(np.mean(vals)) if vals else None,
                m_cnt.most_common(1)[0][0] if m_cnt else None,
            )

        lfm_norm_keys: Dict[str, str] = {akey(k): k for k in lfm_artist_neighbors}
        for ar1, (cnt1, plays1, val1, mid1) in art_stats_cache.items():
            lfm_key = ar1 if ar1 in lfm_artist_neighbors else lfm_norm_keys.get(akey(ar1))
            if not lfm_key:
                continue
            for nb_raw, sc in lfm_artist_neighbors[lfm_key]:
                ar2 = nb_raw if nb_raw in artist_items else artist_by_key.get(akey(nb_raw))
                if not ar2 or ar2 == ar1 or ar2 not in art_stats_cache:
                    continue
                cnt2, plays2, val2, mid2 = art_stats_cache[ar2]
                pair_k = tuple(sorted((akey(ar1), akey(ar2))))

                if sc >= 0.30 and cnt1 >= 3 and cnt2 >= 3 and pair_k not in seen_bridge:
                    seen_bridge.add(pair_k)
                    bridge_cands.append((
                        f"Según el grafo de Last.fm, {ar1} y {ar2} son afines ({round(sc * 100)}%): ¿se confirma también esa cercanía en sonido CLAP y temática lírica dentro de la biblioteca?",
                        [akey(ar1), akey(ar2)],
                    ))

                if sc >= 0.25 and plays1 >= 10 and cnt2 >= 2 and plays2 <= 1 and akey(ar2) not in seen_unplayed_nb:
                    seen_unplayed_nb.add(akey(ar2))
                    unplayed_nb_cands.append((
                        f"Hay muchos scrobbles de {ar1} ({plays1} en Last.fm) y el grafo lo conecta con {ar2} en la biblioteca (apenas reproducido): ¿por qué canciones suyas merece empezar?",
                        [akey(ar1), akey(ar2)],
                    ))

                if (
                    sc >= 0.30
                    and cnt1 >= 3
                    and cnt2 >= 3
                    and pair_k not in seen_div
                    and (
                        (val1 is not None and val2 is not None and abs(val1 - val2) >= 0.40)
                        or (mid1 is not None and mid2 is not None and mid1 != mid2)
                    )
                ):
                    seen_div.add(pair_k)
                    div_cands.append((
                        f"Last.fm empareja a {ar1} y {ar2}, pero sus letras en la biblioteca toman rumbos distintos: ¿qué los separa realmente?",
                        [akey(ar1), akey(ar2)],
                    ))

        add_family("entity", "lastfm_graph_library_bridge", bridge_cands[:8], kind="lastfm_graph")
        add_family("entity", "lastfm_graph_unplayed_neighbor", unplayed_nb_cands[:8], kind="lastfm_graph")
        add_family("insight", "lastfm_graph_vs_sonic_divergence", div_cands[:8], kind="lastfm_graph")

    if lfm_track_neighbors:
        t_pair_cands: List[Tuple[str, Any]] = []
        seen_tp: Set[Tuple[int, int]] = set()
        for tid1, nbrs in lfm_track_neighbors.items():
            it1 = id_to_active.get(int(tid1))
            if not it1 or not valid_track(it1):
                continue
            for tid2, sc in nbrs:
                if sc < 0.20:
                    continue
                it2 = id_to_active.get(int(tid2))
                if not it2 or not valid_track(it2):
                    continue
                if akey(it1.get("artist")) == akey(it2.get("artist")):
                    continue
                pk = (min(int(tid1), int(tid2)), max(int(tid1), int(tid2)))
                if pk in seen_tp:
                    continue
                seen_tp.add(pk)
                t_pair_cands.append((
                    f'Last.fm conecta "{str(it1["title"]).strip()}" ({str(it1["artist"]).strip()}) con "{str(it2["title"]).strip()}" ({str(it2["artist"]).strip()}): ¿qué comparten en letra y atmósfera?',
                    [akey(it1["artist"]), akey(it2["artist"])],
                ))
                if len(t_pair_cands) >= 8:
                    break
            if len(t_pair_cands) >= 8:
                break
        add_family("entity", "lastfm_track_graph_pair", t_pair_cands, kind="lastfm_graph")

    return families
