"""The repeat ladder (spec section 5): choose the footage of one (video, word) so that nothing repeats until it has to.

  1. a clip never used for this word            2. an unused window of a used clip
  3. an unused variant of a used window         4. the least recently used (clip, window, variant) triple
  5. a procedural macro shot of the word's own generated 3D object (no stock at all)

``LadderState`` is the usage history of one word (sets + a recency order), updated incrementally, so a planner simulation of thousands of
videos stays cheap. ``extra_used`` carries the choices already made earlier in the SAME video (the song sings every word twice), so two
blocks of one video never get the same triple. A choice is a pure function of the pool, the usage log, ``extra_used`` and the rng."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from engine.footage.pool import Pool, Window
from engine.footage.variant import BASE_ID, all_variants

MACRO_RUNG = 5
RUNG_NAMES = {1: "unused clip", 2: "unused window", 3: "unused variant", 4: "least recently used", 5: "3D macro shot"}
ALL_VARIANT_IDS = [v.id for v in all_variants()]


@dataclass
class Choice:
    rung: int
    window: Window | None
    variant_id: str

    @property
    def triple(self) -> tuple | None:
        return None if self.window is None else (*self.window.key, self.variant_id)


class LadderState:
    """What has been used for one word: clips, windows, variants per window, and the recency order of the triples."""

    def __init__(self) -> None:
        self.clips: set[str] = set()
        self.windows: set[tuple] = set()
        self.variants: dict[tuple, set[str]] = {}
        self.order: OrderedDict[tuple, None] = OrderedDict()           # oldest use first; re-use moves a triple to the end

    @staticmethod
    def from_usage(usage: list[tuple]) -> LadderState:
        st = LadderState()
        for u in usage:
            st.add(tuple(u))
        return st

    def add(self, triple: tuple) -> None:
        clip, start, variant = triple
        self.clips.add(clip)
        self.windows.add((clip, start))
        self.variants.setdefault((clip, start), set()).add(variant)
        self.order[triple] = None
        self.order.move_to_end(triple)

    def copy_with(self, extra: list[tuple] | None) -> LadderState:
        if not extra:
            return self
        st = LadderState()
        st.clips, st.windows = set(self.clips), set(self.windows)
        st.variants = {k: set(v) for k, v in self.variants.items()}
        st.order = OrderedDict(self.order)
        for t in extra:
            st.add(tuple(t))
        return st


def choose_state(wins: list[Window], state: LadderState, rng: np.random.Generator) -> Choice:
    if not wins:
        return Choice(MACRO_RUNG, None, BASE_ID)

    def pick(xs):
        return xs[int(rng.integers(0, len(xs)))]
    fresh = [w for w in wins if w.clip_id not in state.clips]
    if fresh:
        return Choice(1, pick(fresh), BASE_ID)
    unused_win = [w for w in wins if w.key not in state.windows]
    if unused_win:
        return Choice(2, pick(unused_win), BASE_ID)
    avail = []
    for w in wins:
        used = state.variants.get(w.key, set()) - {BASE_ID}           # the unmodified window does not use up a variant cell
        if len(used) < len(ALL_VARIANT_IDS):
            avail.append((w, used))
    if avail:
        least = min(len(u) for _, u in avail)                          # spread over the windows first
        w, used = pick([(w, u) for w, u in avail if len(u) == least])
        return Choice(3, w, pick([v for v in ALL_VARIANT_IDS if v not in used]))
    by_key = {w.key: w for w in wins}
    for c, s, v in state.order:                                        # oldest first = least recently used
        if (c, s) in by_key:
            return Choice(4, by_key[(c, s)], v)
    return Choice(MACRO_RUNG, None, BASE_ID)


def choose_from(wins: list[Window], usage: list[tuple], rng: np.random.Generator, extra_used: list[tuple] | None = None) -> Choice:
    """Pure ladder from a usage list [(clip, window_start, variant)] (oldest first)."""
    return choose_state(wins, LadderState.from_usage(usage).copy_with(extra_used), rng)


def choose(word_id: str, pool: Pool, rng: np.random.Generator, extra_used: list[tuple] | None = None) -> Choice:
    usage = [(c, s, v) for c, s, v, _ts in pool.usage(word_id)]
    return choose_from(pool.windows(word_id), usage, rng, extra_used)


__all__ = ["Choice", "LadderState", "MACRO_RUNG", "RUNG_NAMES", "choose", "choose_from", "choose_state"]
