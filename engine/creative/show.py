"""Show compositor (spec v3 M4): turns a song into a frame-exact timeline of segments and renders them live.

    dance (intro, with title)  ->  letter blocks, one per sung "X is for Y" line  ->  dance (A-Z recital / gaps)  ->  ...  ->  dance (outro)

Every segment boundary is a frame number on the song's real clock (``Slot.f0`` / ``f1``), so picture and audio never drift. Only one
segment's meshes live in memory at a time. The stage genome changes every few blocks (sampled group size) so a video is not one
backdrop; each block and dance scene draws its own camera, look, motion and caption genomes from its seed-tree node."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from catalog.grammars import load_all
from engine.core.consts import CAND_K, FPS, MIN_DANCE_FRAMES, MIN_LYRIC_LETTERS, NOVELTY_FRAMES
from engine.core.params import P, build_context
from engine.core.seedtree import SeedTree
from engine.core.variation import ParamLog
from engine.creative.block import Block3D
from engine.creative.dance_scene import DanceScene
from engine.creative.director import plan_block
from engine.creative.schedule import Slot, schedule_blocks
from engine.creative.stage import STAGE_SPEC
from engine.footage.ladder import MACRO_RUNG, RUNG_NAMES, Choice
from engine.footage.ladder import choose as choose_footage
from engine.footage.pool import Pool
from engine.footage.shot import FootageShot
from engine.footage.variant import BASE_ID, Variant, realise
from engine.lexicon import Lexicon, load_lexicon, norm
from engine.music.lyrics import LyricBlock, find_lyric_blocks, grid_blocks
from engine.render.gl import GL
from engine.render.toy import ToyRenderer
from engine.unique.store import choose

load_all()


@dataclass
class Segment:
    kind: str                     # dance | block
    f0: int
    f1: int
    slot: Slot | None = None
    title: str = ""
    key: str = ""
    stage_idx: int = 0

    @property
    def n(self) -> int:
        return self.f1 - self.f0


STOCK_CATEGORIES = {"animal", "food", "vehicle", "nature", "instrument"}   # stock clips only for these words


class Show:
    def __init__(self, mm, seed: int, lex: Lexicon | None = None, log: ParamLog | None = None, store=None, pool: Pool | None = None, video_id: str = ""):
        self.mm, self.tree, self.log = mm, SeedTree(seed), log if log is not None else ParamLog()
        self.lex = lex or load_lexicon()
        self.store, self.pool, self.video_id = store, pool, video_id
        words = [w for w in mm.words]
        self.lyrics: list[LyricBlock] = find_lyric_blocks(words, self.lex) if words else []
        self.lyric_mode = len({b.letter for b in self.lyrics}) >= MIN_LYRIC_LETTERS
        if not self.lyric_mode:
            self.lyrics = grid_blocks(mm.beatmap, self.lex, self.tree.node("video/grid").rng)
        self.slots = schedule_blocks(self.lyrics, mm.beatmap, self.tree, self.log)
        self.total_frames = int(round(mm.duration * FPS))
        with build_context(self.tree.node("video/stagegroup"), self.log):
            self.group = P((3, 6), "blocks_per_stage", integer=True)
        self.stage_gs: dict[int, dict] = {}
        self._plans: dict[int, object] = {}                       # block plans actually used (preview and render share them)
        self.segments = self._segments()
        self.footage: dict[int, Choice] = self._plan_footage()

    # ── planning ────────────────────────────────────────────────────────────
    def stage_genome(self, idx: int) -> dict:
        if idx not in self.stage_gs:
            node = self.tree.node(f"video/stage{idx}")
            hist = np.zeros((0, STAGE_SPEC.dim))
            if self.stage_gs:
                from engine.unique import genome as G
                hist = np.stack([G.encode(STAGE_SPEC, g) for g in self.stage_gs.values()])
            g, _d = choose(STAGE_SPEC, node.rng, hist, None, CAND_K)
            from engine.creative.director import log_genome
            log_genome(self.log, node.path, STAGE_SPEC, g)
            self.stage_gs[idx] = g
        return self.stage_gs[idx]

    def _segments(self) -> list[Segment]:
        segs: list[Segment] = []
        cur = 0
        for k, s in enumerate(self.slots):
            if s.f0 - cur >= MIN_DANCE_FRAMES:
                segs.append(Segment("dance", cur, s.f0, title="A B C" if not segs else "", key=f"video/dance{len(segs)}", stage_idx=k // self.group))
            elif s.f0 > cur and segs:
                segs[-1].f1 = s.f0
            segs.append(Segment("block", s.f0, s.f1, slot=s, stage_idx=k // self.group))
            cur = s.f1
        if self.total_frames - cur >= MIN_DANCE_FRAMES:
            segs.append(Segment("dance", cur, self.total_frames, key=f"video/dance{len(segs)}", stage_idx=len(self.slots) // self.group))
        return segs

    # ── footage ladder (spec section 5) ─────────────────────────────────────
    def _plan_footage(self) -> dict[int, Choice]:
        """One ladder choice per block, in song order. Two per-video rules sit on top of the ladder:
        * stock footage is never used for the same word twice in one video (the second sung occurrence is always the 3D macro shot);
        * of the blocks that could show stock (first occurrence of a word that has pool footage), a per-video share of 30-50 % (sampled)
          is rendered as the 3D macro shot as well - chosen at random from the seed tree."""
        out: dict[int, Choice] = {}
        self.footage_why: dict[int, str] = {}
        first: dict[str, int] = {}
        safe: set[str] = set()
        for s in self.slots:
            first.setdefault(norm(s.lyric.entry.word), s.k)
            if s.lyric.entry.category in STOCK_CATEGORIES:
                safe.add(norm(s.lyric.entry.word))
        eligible = [k for w, k in first.items() if self.pool is not None and w in safe and self.pool.windows(w)]
        with build_context(self.tree.node("video/footage_plan"), self.log):
            self.macro_share = P((0.3, 0.5), "macro_share")
        n_macro = int(round(self.macro_share * len(eligible)))
        rng = self.tree.node("video/footage_plan").rng
        macro = {int(k) for k in rng.choice(eligible, size=n_macro, replace=False)} if n_macro else set()
        for s in self.slots:
            wid = norm(s.lyric.entry.word)
            if self.pool is None or first[wid] != s.k:
                out[s.k], why = Choice(MACRO_RUNG, None, BASE_ID), "second occurrence of the word" if self.pool is not None else "no pool"
            elif wid not in safe:
                out[s.k], why = Choice(MACRO_RUNG, None, BASE_ID), "no stock for this kind of word (people / objects)"
            elif s.k in macro:
                out[s.k], why = Choice(MACRO_RUNG, None, BASE_ID), "per-video macro share"
            else:
                out[s.k] = choose_footage(wid, self.pool, self.tree.node(f"video/block/{s.k}/footage").rng)
                why = "ladder" if out[s.k].window is not None else "no footage in the pool"
            self.footage_why[s.k] = why
            self.log.record(f"video/block/{s.k}/footage/rung", out[s.k].rung)
        return out

    def commit(self) -> None:
        """Record this video's footage usage in the registry (call after the video rendered successfully)."""
        if self.pool is None:
            return
        for k, ch in self.footage.items():
            if ch.window is not None:
                self.pool.record_use(ch.window, ch.variant_id, self.video_id)

    def footage_report(self) -> list[str]:
        lines = [f"block {k:2d} {self.slots[k].lyric.letter} {self.slots[k].lyric.word:10s} rung {c.rung} ({RUNG_NAMES[c.rung]})"
                 + (f"  {c.window.clip_id} {c.variant_id}" if c.window else f"  [{self.footage_why[k]}]") for k, c in self.footage.items()]
        counts = {r: sum(c.rung == r for c in self.footage.values()) for r in RUNG_NAMES}
        why = {w: sum(v == w for v in self.footage_why.values()) for w in sorted(set(self.footage_why.values()))}
        return [*lines, "rungs: " + ", ".join(f"{r}={n}" for r, n in counts.items()), f"macro share {self.macro_share:.2f}; reasons: {why}"]

    def credits(self) -> str:
        seen, out = set(), []
        for c in self.footage.values():
            if c.window and c.window.clip_id not in seen:
                seen.add(c.window.clip_id)
                out.append(f"{c.window.author or 'unknown'} ({c.window.source}) {c.window.page_url}".strip())
        return "Footage: " + "; ".join(out) if out else ""

    def _shot(self, seg: Segment, plan, ga: GL):
        ch = self.footage.get(seg.slot.k)
        if ch is None or ch.window is None:
            return None
        node = self.tree.node(f"video/block/{seg.slot.k}/footage/variant")
        with build_context(node, self.log):
            params = realise(Variant.parse(ch.variant_id))
        n = max(seg.slot.timeline.frames["n"] - seg.slot.timeline.frames["wipe"], 1)
        return FootageShot(ch.window, params, ga.W, ga.H, n)

    def plan_all(self) -> list:
        """Plan every block (genomes, motion, layout, timeline ...) WITHOUT building or rendering anything - the planner alone."""
        plans = []
        for seg in self.segments:
            if seg.kind == "block":
                ent = seg.slot.lyric.entry
                plans.append(plan_block(self.tree, seg.slot.k, seg.slot.lyric.letter, ent.word, ent.grammar, self.stage_genome(seg.stage_idx), self.store, self.log,
                                        seg.slot.bpm, fp_fn=None, timeline=seg.slot.timeline, build_as=ent.build_as or None))
        return plans

    def used_plans(self) -> list:
        return [self._plans[k] for k in sorted(self._plans)]

    def commit_genomes(self, plans: list) -> None:
        from engine.creative.director import commit_plan
        if self.store is not None:
            with self.store.batch():
                for p in plans:
                    commit_plan(self.store, p, self.video_id)

    def block_plan(self, seg: Segment, tr: ToyRenderer, ga: GL):
        s = seg.slot
        if s.k in self._plans:
            return self._plans[s.k]
        from engine.geom.grammar import GRAMMARS
        from engine.render.objects3d import fingerprint_object
        ent = s.lyric.entry
        gr = GRAMMARS[ent.grammar]

        def fp(genome):
            return fingerprint_object(ga, tr, gr, genome, ent.build_as or ent.word)
        plan = plan_block(self.tree, s.k, s.lyric.letter, ent.word, ent.grammar, self.stage_genome(seg.stage_idx), self.store, self.log, s.bpm,
                          fp_fn=fp, timeline=s.timeline, build_as=ent.build_as or None)
        self._plans[s.k] = plan
        return plan

    # ── rendering ───────────────────────────────────────────────────────────
    def renderer(self, seg: Segment, tr: ToyRenderer, ga: GL, gb: GL):
        """Build the renderer for one segment (caller releases it)."""
        if seg.kind == "block":
            plan = self.block_plan(seg, tr, ga)
            return Block3D(tr, plan, self.tree, self.log, ga, gb, footage=self._shot(seg, plan, ga))
        return DanceScene(tr, self.tree, self.log, ga, gb, self.mm, self.stage_genome(seg.stage_idx), seg.f0, seg.f1, key=seg.key, title=seg.title)

    def preview(self, tr: ToyRenderer, ga: GL, gb: GL, k: int = NOVELTY_FRAMES) -> list[np.ndarray]:
        """``k`` RGB frames spread evenly over the whole video (for the novelty gate), rendered at the size of ``ga``; builds each segment once."""
        out: list[np.ndarray] = []
        cur: tuple[Segment, object] | None = None
        for f in sorted(int((i + 0.5) * self.total_frames / k) for i in range(k)):
            seg = next(sg for sg in self.segments if sg.f0 <= f < sg.f1)
            if cur is None or cur[0] is not seg:
                if cur is not None:
                    cur[1].release()
                cur = (seg, self.renderer(seg, tr, ga, gb))
            out.append(np.ascontiguousarray(cur[1].render(f - seg.f0)[::-1, :, :3]))
        if cur is not None:
            cur[1].release()
        return out

    def frames(self, tr: ToyRenderer, ga: GL, gb: GL, f_from: int = 0, f_to: int | None = None):
        """Yield ``(frame_number, nv12 buffer)`` for the requested absolute range, one segment's renderer alive at a time."""
        f_to = self.total_frames if f_to is None else f_to
        for seg in self.segments:
            if seg.f1 <= f_from or seg.f0 >= f_to:
                continue
            r = self.renderer(seg, tr, ga, gb)
            try:
                for f in range(max(seg.f0, f_from), min(seg.f1, f_to)):
                    yield f, r.render_nv12(f - seg.f0)
            finally:
                r.release()

    def describe(self) -> list[str]:
        out = []
        for sg in self.segments:
            if sg.kind == "block":
                ln = sg.slot.lyric
                out.append(f"{sg.f0:6d}-{sg.f1:6d} block {ln.letter} {ln.word} ({ln.entry.grammar}{'' if ln.entry.known else ', unknown word'})")
            else:
                out.append(f"{sg.f0:6d}-{sg.f1:6d} dance {sg.title or ''}")
        return out


__all__ = ["Segment", "Show"]
