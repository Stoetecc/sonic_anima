"""Pruebas unitarias y de integración para backend/retag_lyrics.py y la mejora en _parse_lrclib_payload."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import soundfile as sf
from mutagen.flac import FLAC
from mutagen.id3 import Encoding, USLT
from mutagen.mp3 import MP3

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import get_db_connection, init_db, save_track_lyrics_atomic  # noqa: E402
import retag_lyrics as rl  # noqa: E402
import services.lyrics_service as lyr_svc  # noqa: E402
from services.lyrics_service import (  # noqa: E402
    LyricsCaptureOrchestrator,
    _AsyncRateLimiter,
    _parse_lrclib_payload,
    extract_local_lyrics,
    fetch_lrclib_lyrics,
    fetch_remote_lyrics,
    is_remote_better_than_suspicious_local,
    is_suspicious_lyrics_text,
)


def _create_temp_flac(path: Path, lyrics: str = "") -> None:
    data = np.zeros(4410, dtype=np.float32)  # 0.1s silencio
    sf.write(str(path), data, 44100, format="FLAC")
    if lyrics:
        audio = FLAC(str(path))
        audio["LYRICS"] = [lyrics]
        audio["UNSYNCEDLYRICS"] = [lyrics]
        audio.save()


def _create_temp_mp3(path: Path, uslt_text: str = "") -> None:
    wav_path = path.with_suffix(".tmp.wav")
    data = np.zeros(4410, dtype=np.float32)
    sf.write(str(wav_path), data, 44100, format="WAV")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(wav_path),
        "-codec:a",
        "libmp3lame",
        "-b:a",
        "128k",
        "-loglevel",
        "error",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    wav_path.unlink(missing_ok=True)
    if uslt_text:
        audio = MP3(str(path))
        if audio.tags is None:
            audio.add_tags()
        audio.tags.add(USLT(encoding=Encoding.UTF16, lang="eng", desc="", text=uslt_text))
        audio.save(v2_version=3)


def _seed_test_db(db_path: Path, tracks_spec: list[dict]) -> None:
    init_db(db_path)
    with get_db_connection(db_path) as conn:
        for t in tracks_spec:
            conn.execute(
                """
                INSERT INTO tracks (
                    id, file_path, file_name, folder_root, file_size_bytes, partial_hash,
                    format, title, artist, album, genre, year,
                    is_instrumental, musical_key, is_live,
                    status, preset_analyzed, preset_level,
                    scalar_metrics_json, stats_metrics_json, external_metadata_json,
                    analyzed_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, 1024, ?,
                    ?, ?, ?, ?, 'Metal', 2022,
                    ?, 'C minor', 0,
                    'COMPLETED', 'full', 2,
                    ?, '{}', '{}',
                    datetime('now'), datetime('now')
                )
                """,
                (
                    t["id"],
                    t["file_path"],
                    Path(t["file_path"]).name,
                    str(Path(t["file_path"]).parent),
                    f"hash_{t['id']}",
                    t.get("format", "FLAC"),
                    t["title"],
                    t["artist"],
                    t.get("album", "Test Album"),
                    t.get("is_instrumental", 0),
                    json.dumps({"duration_sec": t.get("duration_sec", 240.0)}),
                ),
            )
        conn.commit()


class TestRetagLyrics(unittest.TestCase):
    def test_parse_lrclib_prefers_complete_synced_over_truncated_plain(self) -> None:
        truncated_plain = (
            "Eye for an eye\nOpinions like opiates\nTooth for a tooth\n"
            "Comments like convictions, truth is what you believe\n"
            "Eye for an eye, opinions like opiates, tooth for a tooth\n"
            "Comments like convictions, truth is what you believe\n"
            "Eye for an eye, opinions like opiates\nCommen"
        )
        full_synced = (
            "[00:15.00] Eye for an eye\n"
            "[00:18.00] Opinions like opiates\n"
            "[00:21.00] Tooth for a tooth\n"
            "[00:24.00] Comments like convictions, truth is what you believe\n"
            "[00:28.00] Eye for an eye, opinions like opiates, tooth for a tooth\n"
            "[00:32.00] Comments like convictions, truth is what you believe\n"
            "[00:36.00] This complete version continues for many more verses and lines\n"
            "[00:40.00] Explaining every stanza cleanly without any 255-char cutoff\n"
            "[00:44.00] No more truncated endings or missing choruses in the middle\n"
            "[00:48.00] Reaching the true ending of Cancer Culture properly\n"
        )
        parsed = _parse_lrclib_payload(
            {"instrumental": False, "plainLyrics": truncated_plain, "syncedLyrics": full_synced},
            title="Cancer Culture",
            artist="Decapitated",
        )
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertTrue(parsed["found"])
        self.assertEqual(parsed["is_synced"], 1)
        self.assertGreater(len(parsed["plain_lyrics"]), len(truncated_plain) + 40)
        self.assertIn("Reaching the true ending of Cancer Culture properly", parsed["plain_lyrics"])

    def test_classify_embedded_issues_and_cloned_groups(self) -> None:
        # 255 chars cutoff (cluster de 2 en el mismo álbum)
        txt_255_a = ("Word " * 50 + "final")[:255]
        txt_255_b = ("Line " * 50 + "trail")[:255]
        # 1024-byte mid-word cutoff
        txt_1024 = ("Complete line of verse for testing cutoff\n" * 24) + "Guide\nRe"
        txt_1024 = txt_1024[:1018]
        # Cloned across distinct titles
        cloned_lyric = "These are identical lyrics copied across completely unrelated songs in the same release\nSecond verse line here"
        # Same song remaster (should NOT be cloned)
        same_song_lyric = "We stand together in the dark waiting for the storm to pass\nNever surrender tonight"
        # Wall of text + ""
        wall_lyric = '""' + ("Single line without breaks " * 14)
        # Dirty license + short ellipsis
        dirty_lyric = "Some partial verse here\nMore lines\n******* This Lyrics is NOT for Commercial use *******"
        ellipsis_lyric = "First line of metal song\nSecond line of metal song\nFinal cut line..."
        normal_lyric = "Line one of normal song\nLine two of normal song\nLine three of normal song\nLine four of normal song."

        items = [
            rl.TrackAuditItem(1, "a1.flac", "Allegaeon", "Only Loss", "DAMNUM", "FLAC", 0, 413.0, "found", "embedded_tag", 0, txt_255_a, ""),
            rl.TrackAuditItem(2, "a2.flac", "Allegaeon", "Vermin", "DAMNUM", "FLAC", 0, 311.0, "found", "embedded_tag", 0, txt_255_b, ""),
            rl.TrackAuditItem(3, "f1.flac", "Fallujah", "Step Through the Portal", "Xenotaph", "FLAC", 0, 260.0, "found", "embedded_tag", 0, txt_1024, ""),
            rl.TrackAuditItem(4, "c1.flac", "Beneath", "Bitter", "Dystopia", "FLAC", 0, 180.0, "found", "embedded_tag", 0, cloned_lyric, ""),
            rl.TrackAuditItem(5, "c2.flac", "Beneath", "Condemned", "Dystopia", "FLAC", 0, 190.0, "found", "embedded_tag", 0, cloned_lyric, ""),
            rl.TrackAuditItem(6, "r1.flac", "Slipknot", "The Hollow", "Vol 1", "FLAC", 0, 200.0, "found", "embedded_tag", 0, same_song_lyric, ""),
            rl.TrackAuditItem(7, "r2.flac", "Slipknot", "Hollow (2024 Remaster)", "Vol 1", "FLAC", 0, 200.0, "found", "embedded_tag", 0, same_song_lyric, ""),
            rl.TrackAuditItem(8, "w1.flac", "Leprous", "Bilateral", "Bilateral", "FLAC", 0, 240.0, "found", "embedded_tag", 0, wall_lyric, ""),
            rl.TrackAuditItem(9, "d1.flac", "Band", "Licensed Cut", "Alb", "FLAC", 0, 200.0, "found", "embedded_tag", 0, dirty_lyric, ""),
            rl.TrackAuditItem(10, "e1.flac", "Band", "Ellipsis Cut", "Alb", "FLAC", 0, 200.0, "found", "embedded_tag", 0, ellipsis_lyric, ""),
            rl.TrackAuditItem(11, "n1.flac", "Band", "Normal Song", "Alb", "FLAC", 0, 200.0, "found", "embedded_tag", 0, normal_lyric, ""),
        ]
        rl.classify_embedded_issues(items)

        by_id = {it.track_id: it for it in items}
        self.assertIn("trunc_255", by_id[1].issue_tags)
        self.assertIn("trunc_255", by_id[2].issue_tags)
        self.assertIn("trunc_1024", by_id[3].issue_tags)
        self.assertIn("cloned", by_id[4].issue_tags)
        self.assertIn("cloned", by_id[5].issue_tags)
        self.assertEqual(by_id[6].issue_tags, [])
        self.assertEqual(by_id[7].issue_tags, [])
        self.assertIn("wall_of_text", by_id[8].issue_tags)
        self.assertIn("dirty_or_ellipsis", by_id[9].issue_tags)
        self.assertIn("dirty_or_ellipsis", by_id[10].issue_tags)
        self.assertEqual(by_id[11].issue_tags, [])
        self.assertEqual(by_id[11].priority, "")

    def test_should_replace_lyrics_guards(self) -> None:
        old_255 = "A" * 255
        # Rechaza candidato igual de corto/truncado
        ok, _ = rl.should_replace_lyrics("p1", ["trunc_255"], old_255, "B" * 255)
        self.assertFalse(ok)

        # Acepta reemplazo completo
        full_cand = "Verse one line one\nVerse one line two\n" * 15
        ok, reason = rl.should_replace_lyrics("p1", ["trunc_255"], old_255, full_cand)
        self.assertTrue(ok, reason)

        # Dueño real de letra clonada se mantiene intacto
        cloned_text = "Unique real song lyrics\nSecond line\nThird line\nFourth line\nFifth line\n"
        ok, reason = rl.should_replace_lyrics("p1", ["cloned"], cloned_text, cloned_text)
        self.assertFalse(ok)
        self.assertEqual(reason, "owner_of_cloned_lyric")

        # Otra canción del grupo clonado con su propia letra sí se reemplaza
        other_text = "Completely different real song lyrics\nWith multiple verses\nAnd choruses\nAnd outro\nFinal line"
        ok, _ = rl.should_replace_lyrics("p1", ["cloned"], cloned_text, other_text)
        self.assertTrue(ok)

        # Wall of text requiere >=5 líneas bien formateadas
        wall_old = '""' + ("Flat text without breaks " * 20)
        flat_cand = "Still flat " * 50
        ok, _ = rl.should_replace_lyrics("p1", ["wall_of_text"], wall_old, flat_cand)
        self.assertFalse(ok)

        formatted_cand = "\n".join(f"Properly formatted verse line number {i} here" for i in range(1, 16))
        ok, _ = rl.should_replace_lyrics("p1", ["wall_of_text"], wall_old, formatted_cand)
        self.assertTrue(ok)

    def test_flac_and_mp3_write_lrc_and_rollback_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            flac_path = tmp_dir / "track1.flac"
            mp3_path = tmp_dir / "track2.mp3"
            db_path = tmp_dir / "test_lib.db"
            backup_path = tmp_dir / "backup.jsonl"

            old_flac_lyric = "Old truncated lyric at 255 chars"
            old_mp3_lyric = "Old MP3 lyric before retag"
            _create_temp_flac(flac_path, lyrics=old_flac_lyric)
            _create_temp_mp3(mp3_path, uslt_text=old_mp3_lyric)

            _seed_test_db(
                db_path,
                [
                    {"id": 1, "file_path": str(flac_path), "format": "FLAC", "artist": "Allegaeon", "title": "Only Loss"},
                    {"id": 2, "file_path": str(mp3_path), "format": "MP3", "artist": "Decapitated", "title": "Cancer Culture"},
                ],
            )

            new_plain = "Complete first verse line\nComplete second verse line\nComplete chorus line\nFinal outro line here"
            new_synced = (
                "[00:01.00]Complete first verse line\n"
                "[00:05.00]Complete second verse line\n"
                "[00:10.00]Complete chorus line\n"
                "[00:15.00]Final outro line here"
            )

            rec1 = rl.write_lyrics_to_audio_file(flac_path, new_plain, new_synced, language="en", write_lrc=True)
            rec1["track_id"] = 1
            rec1["artist"] = "Allegaeon"
            rec1["title"] = "Only Loss"

            rec2 = rl.write_lyrics_to_audio_file(mp3_path, new_plain, "", language="en", write_lrc=False)
            rec2["track_id"] = 2
            rec2["artist"] = "Decapitated"
            rec2["title"] = "Cancer Culture"

            with backup_path.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(rec1) + "\n")
                fh.write(json.dumps(rec2) + "\n")

            # Verificar escritura con extract_local_lyrics
            self.assertTrue(flac_path.with_suffix(".lrc").exists())
            ext_flac = extract_local_lyrics(flac_path, "Only Loss", "Allegaeon")
            self.assertTrue(ext_flac["found"])
            self.assertEqual(ext_flac["is_synced"], 1)
            self.assertIn("Final outro line here", ext_flac["plain_lyrics"])

            # También verificar el tag embebido directo del FLAC (sin sidecar)
            flac_audio = FLAC(str(flac_path))
            self.assertEqual(flac_audio["LYRICS"], [new_plain])
            self.assertEqual(flac_audio["SYNCEDLYRICS"], [new_synced])
            self.assertNotIn("unsyncedlyrics", flac_audio.tags)

            ext_mp3 = extract_local_lyrics(mp3_path, "Cancer Culture", "Decapitated")
            self.assertTrue(ext_mp3["found"])
            self.assertEqual(ext_mp3["source"], "embedded_tag")
            self.assertIn("Final outro line here", ext_mp3["plain_lyrics"])

            # Rollback completo
            rb = rl.rollback_from_backup(backup_path, db_path=db_path, sync_db=True)
            self.assertEqual(rb["errors"], 0)
            self.assertEqual(rb["restored"], 2)
            self.assertFalse(flac_path.with_suffix(".lrc").exists())

            ext_flac_after = extract_local_lyrics(flac_path, "Only Loss", "Allegaeon")
            self.assertEqual(ext_flac_after["plain_lyrics"], old_flac_lyric)
            ext_mp3_after = extract_local_lyrics(mp3_path, "Cancer Culture", "Decapitated")
            self.assertEqual(ext_mp3_after["plain_lyrics"], old_mp3_lyric)

    def test_sqlite_sync_p1_resets_llm_and_p2_preserves_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            f1 = tmp_dir / "p1.flac"
            f2 = tmp_dir / "p2.flac"
            db_path = tmp_dir / "sync_test.db"
            backup_dir = tmp_dir / "backups"

            old_255 = ("Truncated lyrics line\n" * 12)[:255]
            _create_temp_flac(f1, lyrics=old_255)
            _create_temp_flac(f2, lyrics="")  # Sin tag embebido aún

            _seed_test_db(
                db_path,
                [
                    {"id": 10, "file_path": str(f1), "format": "FLAC", "artist": "Allegaeon", "title": "Only Loss", "album": "DAMNUM"},
                    {"id": 11, "file_path": str(f2), "format": "FLAC", "artist": "ArtistTwo", "title": "Song Two", "album": "AlbTwo"},
                ],
            )

            # Seed track_lyrics y marcar ambos como ya analizados por LLM
            save_track_lyrics_atomic(10, "found", source="embedded_tag", plain_lyrics=old_255, db_path=db_path)
            p2_plain = "Full lyrics already downloaded from LRCLIB\nSecond verse line\nThird verse line\nFourth verse line"
            save_track_lyrics_atomic(11, "found", source="lrclib", plain_lyrics=p2_plain, db_path=db_path)
            with get_db_connection(db_path) as conn:
                conn.execute("UPDATE track_lyrics SET llm_status='analyzed', summary='Old summary' WHERE track_id IN (10, 11)")
                conn.commit()

            # P1 con --apply debe resetear llm_status a 'pending' y actualizar FTS5
            new_p1_plain = "Complete Only Loss lyrics restored from LRCLIB\n" + ("Additional full stanza line\n" * 12)
            mocked_res = {
                "found": True,
                "lyrics_status": "found",
                "source": "lrclib",
                "is_synced": 0,
                "synced_lrc": "",
                "plain_lyrics": new_p1_plain.strip(),
                "language": "en",
            }
            p1_items = [
                rl.TrackAuditItem(10, str(f1), "Allegaeon", "Only Loss", "DAMNUM", "FLAC", 0, 413.0, "found", "embedded_tag", 0, old_255, "", issue_tags=["trunc_255"], priority="p1")
            ]
            with patch.object(rl, "fetch_best_lyrics_cascade", new=AsyncMock(return_value=(mocked_res, "replace_truncated_with_longer"))):
                res_p1 = asyncio.run(
                    rl.process_candidates(
                        candidates=p1_items,
                        mode="p1",
                        apply_changes=True,
                        db_path=db_path,
                        backup_dir=backup_dir,
                    )
                )
            self.assertEqual(res_p1["stats"].get("updated"), 1)

            # P2 con --apply debe preservar llm_status='analyzed' y cambiar source a 'embedded_tag'
            p2_items = [
                rl.TrackAuditItem(11, str(f2), "ArtistTwo", "Song Two", "AlbTwo", "FLAC", 0, 220.0, "found", "lrclib", 0, p2_plain, "", priority="p2")
            ]
            res_p2 = asyncio.run(
                rl.process_candidates(
                    candidates=p2_items,
                    mode="p2",
                    apply_changes=True,
                    db_path=db_path,
                    backup_dir=backup_dir,
                )
            )
            self.assertEqual(res_p2["stats"].get("updated"), 1)

            with get_db_connection(db_path) as conn:
                r10 = conn.execute("SELECT source, llm_status, summary, plain_lyrics FROM track_lyrics WHERE track_id=10").fetchone()
                r11 = conn.execute("SELECT source, llm_status, summary FROM track_lyrics WHERE track_id=11").fetchone()
                fts_hit = conn.execute("SELECT track_id FROM track_lyrics_fts WHERE track_lyrics_fts MATCH 'restored'").fetchall()

            self.assertEqual(r10["source"], "embedded_tag")
            self.assertEqual(r10["llm_status"], "pending")
            self.assertEqual(r10["summary"], "")
            self.assertIn("Additional full stanza line", r10["plain_lyrics"])
            self.assertTrue(any(int(x[0]) == 10 for x in fts_hit))

            self.assertEqual(r11["source"], "embedded_tag")
            self.assertEqual(r11["llm_status"], "analyzed")
            self.assertEqual(r11["summary"], "Old summary")

    def test_lyrics_service_suspicious_detection_and_better_check(self) -> None:
        trunc_255 = ("Word " * 50 + "light f")[:255]
        trunc_1024 = ("Complete line of verse for testing cutoff\n" * 24) + "Guide\nRe"
        trunc_1024 = trunc_1024[:1018]
        dirty = "First verse\nSecond verse\n******* This Lyrics is NOT for Commercial use *******"
        wall = '""' + ("Flat wall of text without line breaks " * 12)
        clean = "\n".join(f"Clean complete verse line number {i} here." for i in range(1, 10))

        self.assertTrue(is_suspicious_lyrics_text(trunc_255))
        self.assertTrue(is_suspicious_lyrics_text(trunc_1024))
        self.assertTrue(is_suspicious_lyrics_text(dirty))
        self.assertTrue(is_suspicious_lyrics_text(wall))
        self.assertFalse(is_suspicious_lyrics_text(clean))

        self.assertFalse(is_remote_better_than_suspicious_local(trunc_255, trunc_255))
        self.assertTrue(is_remote_better_than_suspicious_local(trunc_255, clean))
        self.assertFalse(is_remote_better_than_suspicious_local(wall, "Flat " * 100))
        self.assertTrue(is_remote_better_than_suspicious_local(wall, "\n".join(["Formatted line " * 3] * 12)))

    def test_fetch_lrclib_lyrics_upgrades_suspicious_get_via_search(self) -> None:
        trunc_255 = ("God chases away the sacred bull\n" * 8)[:255]
        full_text = "\n".join(f"Complete Only Loss verse line number {i} with full ending." for i in range(1, 20))

        class _FakeResp:
            def __init__(self, status_code: int, payload: object) -> None:
                self.status_code = status_code
                self._payload = payload

            def json(self) -> object:
                return self._payload

        class _FakeClient:
            def __init__(self) -> None:
                self.calls: list[str] = []

            async def get(self, url: str, params: dict | None = None) -> _FakeResp:
                self.calls.append(url)
                if url.endswith("/get"):
                    return _FakeResp(
                        200,
                        {
                            "artistName": "Allegaeon",
                            "trackName": "Only Loss",
                            "duration": 413,
                            "plainLyrics": trunc_255,
                            "syncedLyrics": "",
                        },
                    )
                return _FakeResp(
                    200,
                    [
                        {
                            "artistName": "Allegaeon",
                            "trackName": "Only Loss",
                            "albumName": "DAMNUM",
                            "duration": 413,
                            "plainLyrics": trunc_255,
                            "syncedLyrics": "",
                        },
                        {
                            "artistName": "Allegaeon",
                            "trackName": "Only Loss",
                            "albumName": "DAMNUM",
                            "duration": 413,
                            "plainLyrics": full_text,
                            "syncedLyrics": "",
                        },
                    ],
                )

        client = _FakeClient()
        res = asyncio.run(
            fetch_lrclib_lyrics(
                client,  # type: ignore[arg-type]
                _AsyncRateLimiter(0.05),
                "Allegaeon",
                "Only Loss",
                "DAMNUM",
                413.0,
            )
        )
        self.assertTrue(res["found"])
        self.assertEqual(res["plain_lyrics"], full_text)
        self.assertTrue(any(u.endswith("/search") for u in client.calls))

    def test_fetch_remote_lyrics_ovh_fallback_and_cleanup(self) -> None:
        class _FakeResp:
            def __init__(self, status_code: int, payload: object) -> None:
                self.status_code = status_code
                self._payload = payload

            def json(self) -> object:
                return self._payload

        class _FakeOvhClient:
            def __init__(self, lrclib_payload: dict | None = None) -> None:
                self.urls: list[str] = []
                self.lrclib_payload = lrclib_payload

            async def get(self, url: str, params: dict | None = None) -> _FakeResp:
                self.urls.append(url)
                if "lrclib.net" in url:
                    if self.lrclib_payload is not None and url.endswith("/get"):
                        return _FakeResp(200, self.lrclib_payload)
                    return _FakeResp(404, {})
                if "api.lyrics.ovh" in url:
                    return _FakeResp(
                        200,
                        {
                            "lyrics": (
                                "Paroles de la chanson The Crystalline Veil par Fallujah\r\n"
                                "First complete line of lyrics\r\n\r\n\r\n"
                                "Second complete line of lyrics\r\n"
                                "Third complete line of lyrics\r\n"
                                "Fourth complete line of lyrics"
                            )
                        },
                    )
                return _FakeResp(404, {})

        # 1. LRCLIB miss -> fallback to lyrics.ovh + strips French header
        c1 = _FakeOvhClient()
        res1 = asyncio.run(
            fetch_remote_lyrics(
                c1,  # type: ignore[arg-type]
                _AsyncRateLimiter(0.05),
                _AsyncRateLimiter(0.05),
                "Fallujah",
                "The Crystalline Veil",
                "Xenotaph",
                260.0,
            )
        )
        self.assertTrue(res1["found"])
        self.assertEqual(res1["source"], "lyrics_ovh")
        self.assertNotIn("Paroles de la chanson", res1["plain_lyrics"])
        self.assertTrue(any("api.lyrics.ovh" in u for u in c1.urls))

        # 2. LRCLIB instrumental -> does NOT call lyrics.ovh
        c2 = _FakeOvhClient(lrclib_payload={"instrumental": True})
        res2 = asyncio.run(
            fetch_remote_lyrics(
                c2,  # type: ignore[arg-type]
                _AsyncRateLimiter(0.05),
                _AsyncRateLimiter(0.05),
                "Fallujah",
                "Instrumental Track",
                "Xenotaph",
                200.0,
            )
        )
        self.assertFalse(res2["found"])
        self.assertTrue(res2.get("instrumental"))
        self.assertFalse(any("api.lyrics.ovh" in u for u in c2.urls))

    def test_orchestrator_and_single_track_upgrade_or_preserve_suspicious_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            f_upgrade = tmp_dir / "upgrade.flac"
            f_keep = tmp_dir / "keep.flac"
            db_path = tmp_dir / "orch_test.db"

            trunc_255 = ("Truncated embedded line " * 11)[:255]
            _create_temp_flac(f_upgrade, lyrics=trunc_255)
            _create_temp_flac(f_keep, lyrics=trunc_255)

            _seed_test_db(
                db_path,
                [
                    {"id": 1, "file_path": str(f_upgrade), "format": "FLAC", "artist": "Allegaeon", "title": "Only Loss", "album": "DAMNUM"},
                    {"id": 2, "file_path": str(f_keep), "format": "FLAC", "artist": "ObscureBand", "title": "Unknown Song", "album": "Demo"},
                ],
            )

            full_remote = "\n".join(f"Full remote verse line {i} completely restored." for i in range(1, 20))

            async def _fake_remote(client, l_lim, o_lim, artist, title, album="", duration_sec=0.0, use_ovh_fallback=True):
                if artist == "Allegaeon":
                    return {
                        "found": True,
                        "lyrics_status": "found",
                        "source": "lyrics_ovh",
                        "is_synced": 0,
                        "synced_lrc": "",
                        "plain_lyrics": full_remote,
                        "language": "en",
                    }
                return {"found": False}

            with patch.object(lyr_svc, "fetch_remote_lyrics", new=_fake_remote):
                orch = LyricsCaptureOrchestrator(db_path=db_path)
                asyncio.run(
                    orch._run_async(
                        limit=10,
                        use_lrclib=True,
                        include_not_found=False,
                        include_instrumental=False,
                        force=False,
                        track_ids=None,
                    )
                )

                with get_db_connection(db_path) as conn:
                    r1 = conn.execute("SELECT source, plain_lyrics FROM track_lyrics WHERE track_id=1").fetchone()
                    r2 = conn.execute("SELECT source, plain_lyrics FROM track_lyrics WHERE track_id=2").fetchone()

                self.assertEqual(r1["source"], "lyrics_ovh")
                self.assertEqual(r1["plain_lyrics"], full_remote)
                self.assertEqual(r2["source"], "embedded_tag")
                self.assertEqual(r2["plain_lyrics"], trunc_255)

                # Verificar capture_single_track en ambos casos
                res_up = asyncio.run(orch.capture_single_track(1, use_lrclib=True))
                res_kp = asyncio.run(orch.capture_single_track(2, use_lrclib=True))
                self.assertEqual(res_up["source"], "lyrics_ovh")
                self.assertEqual(res_kp["source"], "embedded_tag")
                self.assertEqual(res_kp["plain_lyrics"], trunc_255)


if __name__ == "__main__":
    unittest.main()
