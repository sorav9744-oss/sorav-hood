"""Real 3D cast for the dance scenes: rigged, animated CC0 characters (assets/characters/*.glb, Quaternius via Poly Pizza).

Each dancer is one character playing its own skeletal animations, re-timed so a cycle lands on whole beats and switched on bar lines (
calm moves in quiet parts, jumps and dances when the song is loud). Which characters dance, their colours, sizes, moves and timing all
come from the seed tree, so every video gets a different cast. Every frame is a pure function of time (no state), so frames can be
rendered in any order.
"""
from __future__ import annotations

import colorsys
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from engine.config import ROOT
from engine.geom.material import Material
from engine.render.gltf_char import Character, load
from engine.render.letters3d import Part
from engine.render.toy import ToyRenderer

CHAR_DIR = ROOT / "assets" / "characters"
# moves by energy (names as they appear in the files, after the armature prefix)
HIGH = ["Dance", "Jump", "Jump_Idle", "Run", "Gallop", "Jump_Loop", "Yes"]
MID = ["Dance", "Yes", "Wave", "Walk", "Jump_Idle", "Idle_2", "Idle_Peck"]
LOW = ["Idle", "Wave", "Yes", "Idle_2", "Idle_Peck", "Walk"]
QUADRUPEDS = {"husky", "shiba", "dog", "cat2"}
# the cast that looks good in a kids' video (checked on a contact sheet); the others in assets/characters are not used
ALLOWED = {"bunny", "rabbit", "rabbit_blond", "rabbit_cyan", "rabbit_pigtails", "platformer", "cube_guy", "dino", "frog", "panda",
           "cactoro", "cat2", "dog", "shiba", "husky"}
RECOLOUR_OK = {"rabbit", "rabbit_blond", "rabbit_cyan", "rabbit_pigtails", "platformer", "cube_guy", "dino", "frog"}
BLEND_S = 0.18


@lru_cache(maxsize=1)
def roster() -> list[str]:
    p = CHAR_DIR / "credits.json"
    if not p.exists():
        return []
    return sorted(k for k in json.loads(p.read_text(encoding="utf-8")) if k in ALLOWED and (CHAR_DIR / f"{k}.glb").exists())


def credits_line(names: list[str]) -> str:
    p = CHAR_DIR / "credits.json"
    if not p.exists() or not names:
        return ""
    c = json.loads(p.read_text(encoding="utf-8"))
    who = sorted({c[n].get("creator", "?") for n in names if n in c})
    return f"3D characters by {', '.join(who)} (CC0, poly.pizza)"


def _recolour(col: np.ndarray, shift: float, sat_k: float) -> np.ndarray:
    """Hue-rotate the clearly coloured parts (clothes, fur); leave near-greys (eyes, teeth, outlines) alone."""
    out = col.copy()
    for i in range(len(col)):
        r, g, b = (float(x) for x in col[i, :3])
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        if s > 0.35 and 0.18 < v:
            out[i, :3] = colorsys.hsv_to_rgb((h + shift) % 1.0, min(1.0, s * sat_k), v)
    return out


@dataclass
class _Seg:
    t: float
    anim: str
    rate: float


class Dancer:
    def __init__(self, tr: ToyRenderer, name: str, rng: np.random.Generator, bm, energy_at, t0: float, t1: float):
        self.name = name
        self.ch: Character = load(str(CHAR_DIR / f"{name}.glb"))
        self.quad = name in QUADRUPEDS
        self.size = float(rng.uniform(0.75, 0.9) if self.quad else rng.uniform(0.95, 1.12))
        self.height = self.size
        self.yaw_off = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.1)) if self.quad else float(rng.uniform(-0.15, 0.15))
        col = self.ch.col
        if name in RECOLOUR_OK and rng.random() < 0.5:            # a recoloured variant of the model (clothes / fur only)
            col = _recolour(col, float(rng.uniform(0.08, 0.92)), float(rng.uniform(0.85, 1.15)))
        self.col = col.astype(np.float32)
        self.mat = Material(spec=float(rng.uniform(0.18, 0.35)), shin=float(rng.uniform(18.0, 32.0)), rim=float(rng.uniform(0.10, 0.22)))
        names = set(self.ch.anims)
        pick = lambda pool: [a for a in pool if a in names] or [a for a in ("Idle", "Walk") if a in names] or list(names)  # noqa: E731
        self.pools = {"hi": pick(HIGH), "mid": pick(MID), "lo": pick(LOW)}
        # one move per 1-2 bars, re-timed to whole beats; a fixed phase offset per dancer so the line is not robotic
        self.segs: list[_Seg] = []
        bars = int(rng.integers(1, 3))
        t = t0
        phase = float(rng.uniform(0.0, 0.25))
        while t < t1 + 1.0:
            e = float(np.clip(energy_at(t), 0.0, 1.0))
            pool = self.pools["hi" if e > 0.62 else "mid" if e > 0.3 else "lo"]
            prev = self.segs[-1].anim if self.segs else None
            choices = [a for a in pool if a != prev] or pool
            anim = choices[int(rng.integers(0, len(choices)))]
            ibi = float(bm.ibi_at(t))
            dur = max(self.ch.anims[anim].duration, 0.2)
            k = max(1, int(round(dur / ibi)))
            self.segs.append(_Seg(t, anim, dur / (k * ibi)))
            nxt = float(bm.next_downbeat(t + 0.05))
            for _ in range(bars - 1):
                nxt = float(bm.next_downbeat(nxt + 0.05))
            t = max(nxt, t + 0.5)
        self.phase = phase
        m0 = self._mesh(t0)
        self.gpu = tr.upload(m0)
        self.tr = tr

    def _loc(self, t: float):
        i = max(0, int(np.searchsorted([s.t for s in self.segs], t, side="right")) - 1)
        s = self.segs[i]
        cur = self.ch.local_trs(s.anim, (t - s.t) * s.rate + self.phase)
        if i > 0 and t - s.t < BLEND_S:
            p = self.segs[i - 1]
            prev = self.ch.local_trs(p.anim, (t - p.t) * p.rate + self.phase)
            u = (t - s.t) / BLEND_S
            cur = Character.blend(prev, cur, float(u * u * (3 - 2 * u)))
        return cur

    def _mesh(self, t: float):
        m = self.ch.mesh(self._loc(t))
        m.col = self.col
        return m

    def parts_at(self, t: float) -> list[Part]:
        m = self._mesh(t)
        self.gpu.vbo.write(np.hstack([m.pos, m.nrm, m.col]).astype(np.float32).tobytes())
        return [Part(self.gpu, self.mat, np.eye(4, dtype=np.float32))]

    def release(self) -> None:
        self.gpu.release()


def pick_cast(rng: np.random.Generator, n: int) -> list[str]:
    names = roster()
    if not names:
        return []
    bip = [x for x in names if x not in QUADRUPEDS]
    quad = [x for x in names if x in QUADRUPEDS]
    n_quad = min(len(quad), int(rng.integers(0, max(1, n // 2))))     # mostly two-legged dancers, sometimes an animal friend
    out = list(rng.choice(bip, size=min(n - n_quad, len(bip)), replace=False)) + list(rng.choice(quad, size=n_quad, replace=False))
    rng.shuffle(out)
    return [str(x) for x in out]


__all__ = ["Dancer", "credits_line", "pick_cast", "roster"]
