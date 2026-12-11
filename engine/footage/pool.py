"""Footage pool (spec v3 section 5): trimmed windows of stock clips + a usage log, both in ``registry.sqlite``.

A *window* is a 2-3 s slice of a pooled clip file; it is the unit the repeat ladder works with. ``footage_usage`` records every
(word, clip, window, variant, video) so a later video can prefer something unused. Credits (author, source, page url, licence) are
kept with each window and go into the MP4 metadata of every video that uses it."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from engine.config import ROOT
from engine.core.consts import FOOTAGE_WINDOW_S
from engine.lexicon import norm
from engine.unique.store import GenomeStore

POOL_DIR = ROOT / "footage"


@dataclass(frozen=True)
class Window:
    word_id: str
    clip_id: str            # "<source>:<source_id>"
    path: str
    start: float            # identity of the window: its start time in the SOURCE clip (seconds)
    length: float
    license: str = "Pexels/Pixabay licence"
    author: str = ""
    page_url: str = ""
    offset: float = 0.0     # where playback starts inside ``path`` (0 for a file that is exactly one window)

    @property
    def key(self) -> tuple[str, float]:
        return (self.clip_id, round(self.start, 3))

    @property
    def source(self) -> str:
        return self.clip_id.split(":")[0]


class Pool:
    def __init__(self, store: GenomeStore | None = None):
        self.store = store or GenomeStore()
        self.con = self.store.con
        self.con.execute("""CREATE TABLE IF NOT EXISTS footage_windows (
            id INTEGER PRIMARY KEY AUTOINCREMENT, word_id TEXT, clip_id TEXT, path TEXT, start REAL, length REAL,
            license TEXT, author TEXT, page_url TEXT, added REAL, offset REAL DEFAULT 0, UNIQUE(word_id, clip_id, start))""")
        if "offset" not in {r[1] for r in self.con.execute("PRAGMA table_info(footage_windows)")}:
            self.con.execute("ALTER TABLE footage_windows ADD COLUMN offset REAL DEFAULT 0")
        self.con.execute("""CREATE TABLE IF NOT EXISTS footage_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT, word_id TEXT, clip_id TEXT, window REAL, variant TEXT, video_id TEXT, ts REAL)""")
        self.con.execute("CREATE INDEX IF NOT EXISTS usage_word ON footage_usage(word_id)")
        self.con.commit()

    # ── windows ─────────────────────────────────────────────────────────────
    @staticmethod
    def _rel(path: str) -> str:
        try:
            return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            return path

    @staticmethod
    def _abs(path: str) -> str:
        p = Path(path)
        return str(p if p.is_absolute() else ROOT / p)

    def add(self, w: Window) -> bool:
        w = Window(w.word_id, w.clip_id, self._rel(w.path), w.start, w.length, w.license, w.author, w.page_url, w.offset)
        cur = self.con.execute("INSERT OR IGNORE INTO footage_windows (word_id, clip_id, path, start, length, license, author, page_url, added, offset) VALUES (?,?,?,?,?,?,?,?,?,?)",
                               (w.word_id, w.clip_id, w.path, w.start, w.length, w.license, w.author, w.page_url, time.time(), w.offset))
        self.con.commit()
        return cur.rowcount > 0

    def windows(self, word_id: str) -> list[Window]:
        rows = self.con.execute("SELECT word_id, clip_id, path, start, length, license, author, page_url, offset FROM footage_windows WHERE word_id=? ORDER BY clip_id, start",
                                (word_id,)).fetchall()
        out = []
        for r in rows:                      # only windows whose clip file is on this machine (the server keeps footage/ in its cache)
            w = Window(r[0], r[1], self._abs(r[2]), *r[3:])
            if Path(w.path).exists():
                out.append(w)
        return out

    def count(self, word_id: str | None = None) -> int:
        if word_id:
            return int(self.con.execute("SELECT COUNT(*) FROM footage_windows WHERE word_id=?", (word_id,)).fetchone()[0])
        return int(self.con.execute("SELECT COUNT(*) FROM footage_windows").fetchone()[0])

    def words(self) -> dict[str, int]:
        return {r[0]: r[1] for r in self.con.execute("SELECT word_id, COUNT(*) FROM footage_windows GROUP BY word_id").fetchall()}

    # ── usage ───────────────────────────────────────────────────────────────
    def usage(self, word_id: str) -> list[tuple[str, float, str, float]]:
        """[(clip_id, window_start, variant, ts)] oldest first."""
        return [(r[0], round(r[1], 3), r[2], r[3]) for r in self.con.execute(
            "SELECT clip_id, window, variant, ts FROM footage_usage WHERE word_id=? ORDER BY ts, id", (word_id,)).fetchall()]

    def record_use(self, w: Window, variant_id: str, video_id: str, ts: float | None = None) -> None:
        self.con.execute("INSERT INTO footage_usage (word_id, clip_id, window, variant, video_id, ts) VALUES (?,?,?,?,?,?)",
                         (w.word_id, w.clip_id, w.start, variant_id, video_id, time.time() if ts is None else ts))
        self.con.commit()

    # ── import of the v2 stored library (no new downloads) ─────────────────
    def import_v2(self, words_yaml: Path | None = None, approved_only: bool = True) -> int:
        import yaml
        data = yaml.safe_load((words_yaml or ROOT / "catalog" / "words.yaml").read_text("utf-8"))["words"]
        n = 0
        for x in data:
            for c in x.get("stock_clips") or []:
                p = Path(c["path"])
                p = p if p.is_absolute() else ROOT / p
                if not p.exists() or (approved_only and not c.get("approved")):
                    continue
                n += self.add(Window(norm(x["word"]), f"{c['src']}:{c['id']}", str(p), 0.0, FOOTAGE_WINDOW_S, "Pexels/Pixabay licence", c.get("author", ""), c.get("page_url", "")))
        return n


__all__ = ["POOL_DIR", "Pool", "Window"]
