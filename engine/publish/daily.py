"""Daily run for one channel: render N brand-new videos, upload each to that channel, record it.

    python -m engine.publish.daily --channel A --count 2            # render + upload (first public now, next scheduled)
    python -m engine.publish.daily --channel B --count 1 --no-upload

Uniqueness across BOTH channels:
* every video gets its own seed = sha256(date | channel | index | attempt), and the novelty gate of ``abc make`` keeps it away from
  every earlier video in ``registry.sqlite`` (committed back to the repo after each run);
* titles never repeat and are chosen farthest from the titles of this channel AND the other channel
  (``history/channel_<X>.jsonl`` of this repo + the other repo's file, read from ``OTHER_HISTORY_URL``);
* the song is the least recently used one that the other channel did not use in its last few videos.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import traceback
import urllib.request
from pathlib import Path

import numpy as np

from engine.config import ROOT

HIST_DIR = ROOT / "history"
THUMB_DIR = ROOT / "thumbnail"            # the channel's own thumbnails: one is picked at random for every video
MUSIC_DIR = ROOT / "music"
OTHER_SONGS_AVOID = 4


def _read_jsonl(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def history(channel: str) -> list[dict]:
    p = HIST_DIR / f"channel_{channel}.jsonl"
    return _read_jsonl(p.read_text(encoding="utf-8")) if p.exists() else []


def other_history(channel: str, log=print) -> list[dict]:
    other = "B" if channel == "A" else "A"
    rows = history(other)                                  # a local copy, when this checkout has one
    url = os.environ.get("OTHER_HISTORY_URL")
    if url:
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                rows = _read_jsonl(r.read().decode("utf-8")) or rows
        except Exception as e:  # noqa: BLE001
            log(f"[daily] other channel's history not readable ({e}); using the local copy ({len(rows)} rows)")
    return rows


def _seed(date: str, channel: str, i: int, attempt: int) -> int:
    return int(hashlib.sha256(f"abc-daily|{date}|{channel}|{i}|{attempt}".encode()).hexdigest()[:15], 16)


def song_ok(song: Path) -> bool:
    """A song the daily videos may use: its first pass sings the whole alphabet A..Z in order (no missing or mis-heard letter)."""
    try:
        from engine.lexicon import LETTERS, load_lexicon
        from engine.music.analysis import analyze_music
        from engine.music.lyrics import find_lyric_blocks
        mm = analyze_music(Path(song), log=lambda *a: None)
        blocks = find_lyric_blocks(list(mm.words), load_lexicon()) if mm.words else []
    except Exception:
        return True                       # analysis failed here: the render decides (grid fallback)
    first = "".join(b.letter for b in blocks if b.pass_index == 0)
    return first == LETTERS


def pick_song(store, avoid: set[str]) -> str | None:
    from engine.music.analysis import file_sha
    files = sorted(p for p in MUSIC_DIR.iterdir() if p.suffix.lower() in (".mp3", ".wav", ".m4a", ".flac"))
    if not files:
        return None
    order = sorted(files, key=lambda f: (store.music_last_used(file_sha(f)), f.name))
    order = [f for f in order if song_ok(f)] or order
    for f in order:
        if f.name not in avoid:
            return str(f)
    return str(order[0])


STOCK_CATEGORIES = {"animal", "food", "vehicle", "nature", "instrument"}   # never people / ambiguous objects on a kids' channel
FOOTAGE_PER_WORD = 3          # windows a word should have in the pool before a video uses it
FOOTAGE_BUDGET_S = 900        # at most this long spent downloading footage before one video


def ensure_footage(song: str, store, log=print) -> None:
    """Fill the footage pool for the words this song sings (Pexels + Pixabay; needs PEXELS_API_KEY / PIXABAY_API_KEY)."""
    import time as _t
    from engine.config import cfg
    if not cfg().get("stock_footage", False):
        return
    from engine import env as _env
    if not (_env.key("PEXELS_API_KEY") or _env.key("PIXABAY_API_KEY")):
        log("[daily] stock footage: no PEXELS_API_KEY / PIXABAY_API_KEY - blocks use the 3D shot only")
        return
    from engine.footage.grow import grow
    from engine.footage.pool import Pool
    from engine.lexicon import load_lexicon, norm
    from engine.music.analysis import analyze_music
    from engine.music.lyrics import find_lyric_blocks
    mm = analyze_music(Path(song), log=lambda *a: None)
    blocks = find_lyric_blocks(list(mm.words), load_lexicon()) if mm.words else []
    words = list(dict.fromkeys(norm(b.entry.word) for b in blocks if b.entry.category in STOCK_CATEGORIES))
    pool, t0, added = Pool(store), _t.time(), 0
    for w in words:
        if _t.time() - t0 > FOOTAGE_BUDGET_S:
            log("[daily] stock footage: time budget used, the rest next time")
            break
        have = len(pool.windows(w))
        if have >= FOOTAGE_PER_WORD:
            continue
        try:
            added += grow(w, FOOTAGE_PER_WORD - have, pool, log=log, safe=True)
        except Exception as e:  # noqa: BLE001 - a word without footage just keeps its 3D shot
            log(f"[daily] stock footage for '{w}' failed: {e}")
    log(f"[daily] stock footage: {added} new window(s) for {len(words)} word(s) in {_t.time() - t0:.0f} s")


def pick_thumbnail(seed: int, recent: list[str], out: Path) -> tuple[Path | None, str]:
    """A random image of thumbnail/ (never one of the ``recent`` ones while others are left), as a 1280x720 JPEG under 2 MB."""
    from PIL import Image, ImageOps
    files = sorted(p for p in THUMB_DIR.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if not files:
        return None, ""
    fresh = [f for f in files if f.name not in set(recent)] or files
    rng = np.random.default_rng(seed)
    src = fresh[int(rng.integers(0, len(fresh)))]
    img = ImageOps.fit(Image.open(src).convert("RGB"), (1280, 720), Image.LANCZOS)
    out.parent.mkdir(parents=True, exist_ok=True)
    for q in (92, 85, 75, 65):
        img.save(out, "JPEG", quality=q, optimize=True)
        if out.stat().st_size < 1_900_000:
            break
    return out, src.name


def run(channel: str, count: int, privacy: str, spread_h: float, upload: bool, draft: bool, limit_s: float | None,
        date: str | None, log=print, fill: bool = False) -> int:
    from engine.make3.run import make
    from engine.publish import meta
    from engine.unique.store import GenomeStore

    channel = channel.upper()
    date = date or dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")
    mine, theirs = history(channel), other_history(channel, log)
    meta.EXTRA_HISTORY[:] = [(r["title"], r.get("template", ""), "") for r in reversed(theirs) if r.get("title")]
    log(f"[daily] channel {channel}  date {date}  count {count}  history: own {len(mine)}, other channel {len(theirs)}")

    svc = None
    if upload:
        from engine.publish import youtube as Y
        Y.load_env()
        svc = Y.service(channel)
        log(f"[daily] uploading to: {Y.channel_title(svc)}")

    store = GenomeStore()
    out_dir = ROOT / "out" / "daily"
    HIST_DIR.mkdir(exist_ok=True)
    done_today = sum(1 for r in mine if r.get("date") == date and r.get("video_id"))
    if fill:                              # top the day up to ``count`` real (non-private) uploads: a backup run after a failed one
        posted = sum(1 for r in mine if r.get("date") == date and r.get("video_id") and r.get("privacy") != "private")
        count = max(0, count - posted)
        log(f"[daily] fill: {posted} posted today, {count} to make")
    failures = 0
    for i in range(done_today, done_today + count):
        res = None
        for attempt in range(3):
            avoid = {r.get("music") for r in theirs[-OTHER_SONGS_AVOID:]} | {r.get("music") for r in mine[-1:]}
            song = pick_song(store, avoid)
            seed = _seed(date, channel, i, attempt)
            log(f"[daily] video {i + 1}: seed {seed}  song {Path(song).name if song else '?'}  (attempt {attempt + 1})")
            if song:
                try:
                    ensure_footage(song, store, log)
                except Exception:  # noqa: BLE001
                    log(traceback.format_exc())
            try:
                res = make(seed=seed, music=song, draft=draft, limit_s=limit_s, out_dir=out_dir, store=store, log=log)
            except Exception:  # noqa: BLE001
                log(traceback.format_exc())
                res = None
            if res is not None and res.ok and res.kit:
                break
            log(f"[daily] attempt {attempt + 1} failed: {res.notes if res else 'exception'}")
        if res is None or not res.ok or not res.kit:
            failures += 1
            continue
        kit = res.kit
        recent = [r.get("thumb", "") for r in (mine + theirs)[-12:]]
        thumb, thumb_name = pick_thumbnail(res.seed, recent, Path(res.path).with_suffix(".thumb.jpg"))
        if thumb is None:                        # no thumbnail/ folder: the engine's own frame thumbnail
            thumb, thumb_name = Path(kit["thumbnail"]), "auto"
        row = {"date": date, "channel": channel, "index": i, "seed": res.seed, "music": res.music, "title": kit["title"],
               "template": kit["template"], "file": Path(res.path).name, "seconds": round(res.seconds_video, 1),
               "render_s": res.total_s, "thumb": thumb_name, "arrangement": res.arrangement.get("groove") if res.arrangement else None}
        if svc is not None:
            from engine.publish import youtube as Y
            k = i - done_today
            publish_at = None
            if k > 0 and spread_h > 0 and privacy == "public":
                publish_at = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=spread_h * k)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
            try:
                vid = Y.upload(svc, Path(res.path), kit["title"], kit["description"], kit["tags"], privacy=privacy,
                               publish_at=publish_at, thumbnail=thumb, log=log)
            except Exception:  # noqa: BLE001
                log(traceback.format_exc())
                failures += 1
                continue
            row.update(video_id=vid, url=f"https://youtu.be/{vid}", privacy="scheduled" if publish_at else privacy,
                       publish_at=publish_at)
            log(f"[daily] uploaded: https://youtu.be/{vid}  {'scheduled ' + publish_at if publish_at else privacy}  {kit['title']}")
            for side in (Path(res.path), Path(kit["thumbnail"]), thumb, Path(res.path).with_suffix(".txt")):
                side.unlink(missing_ok=True)
        mine.append(row)
        with open(HIST_DIR / f"channel_{channel}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    store.close()
    log(f"[daily] finished: {count - failures}/{count} ok")
    return 1 if failures else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--channel", required=True, choices=["A", "B", "a", "b"])
    ap.add_argument("--count", type=int, default=2)
    ap.add_argument("--privacy", default="public", choices=["public", "unlisted", "private"])
    ap.add_argument("--spread-hours", type=float, default=8.0, help="the 2nd video is scheduled this many hours after the 1st")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--limit-s", type=float, default=None)
    ap.add_argument("--date", default=None)
    ap.add_argument("--fill", action="store_true", help="--count is the day's total: make only the videos still missing today")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    return run(a.channel, a.count, a.privacy, a.spread_hours, not a.no_upload, a.draft, a.limit_s, a.date, fill=a.fill)


if __name__ == "__main__":
    sys.exit(main())
