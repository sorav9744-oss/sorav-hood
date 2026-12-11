"""Footage variants (spec section 5, rung 3): mirror, crop 1.00-1.18 with a pan direction, speed 0.9-1.1, a slight colour grade.

A variant *id* is a cell of a discrete grid (2 x 4 x 4 x 3 x 4 = 384 cells per window); the actual numbers are sampled inside the cell
(``realise``), so two videos that pick the same cell still differ slightly while the (clip, window, variant) triple stays countable."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.core.consts import FOOTAGE_SPEED, FOOTAGE_ZOOM, TAU, VARIANT_BINS
from engine.core.params import P

BASE_ID = "base"
HUE_CENTRES = np.array([-10.0, -3.0, 3.0, 10.0])


@dataclass(frozen=True)
class Variant:
    mirror: int
    zoom: int
    pan: int
    speed: int
    grade: int

    @property
    def id(self) -> str:
        return f"m{self.mirror}z{self.zoom}p{self.pan}s{self.speed}g{self.grade}"

    @staticmethod
    def parse(vid: str) -> Variant | None:
        if vid == BASE_ID:
            return None
        return Variant(int(vid[1]), int(vid[3]), int(vid[5]), int(vid[7]), int(vid[9]))


def all_variants() -> list[Variant]:
    b = VARIANT_BINS
    return [Variant(m, z, p, s, g) for m in range(2) for z in range(b["zoom"]) for p in range(b["pan"]) for s in range(b["speed"]) for g in range(b["grade"])]


@dataclass
class Realised:
    """The numbers of one variant (identity when the variant is ``None``)."""
    mirror: bool = False
    zoom: float = 1.0
    pan: tuple[float, float] = (0.0, 0.0)
    speed: float = 1.0
    hue: float = 0.0                 # degrees
    sat: float = 1.0
    gain: float = 1.0


def _bin(lo: float, hi: float, i: int, n: int) -> tuple[float, float]:
    return lo + (hi - lo) * i / n, lo + (hi - lo) * (i + 1) / n


def realise(v: Variant | None) -> Realised:
    """Sample the variant's numbers inside its cell. Call inside a ``build_context`` (the values are logged)."""
    if v is None:
        return Realised()
    b = VARIANT_BINS
    zl, zh = _bin(*FOOTAGE_ZOOM, v.zoom, b["zoom"])
    sl, sh = _bin(*FOOTAGE_SPEED, v.speed, b["speed"])
    ang = (v.pan + P((0.1, 0.9), "pan.in")) * TAU / b["pan"]
    return Realised(bool(v.mirror), P((zl, zh), "zoom"), (float(np.cos(ang)), float(np.sin(ang))), P((sl, sh), "speed"),
                    float(HUE_CENTRES[v.grade]) + P((-1.5, 1.5), "hue"), P((0.92, 1.08), "sat"), P((0.95, 1.06), "gain"))
