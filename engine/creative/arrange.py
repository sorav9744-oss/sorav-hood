"""Re-arranger: a fresh backing track under the song's own vocal, different for every video (spec §0 applies).

Input: the Demucs stems of one of the user's songs (vocals / drums / bass / other) and its ``Harmony`` (beat grid snapped
to the original drums, bar phase, key, one chord per beat, vocal activity). The vocal stem is kept untouched (no pitch
or tempo change, so no artefacts and the lyrics stay exactly on the video's timeline). Everything under it is new:

* groove family (``catalog/arrange/grooves.yaml``) + per-video mutations (ghosts, density, swing, humanising, fills);
* a drum kit synthesised from sampled parameters (round-robin variants per hit);
* bass line style and timbre, chord instrument, its rhythm and voicings (voice-led), optional pad bed and sparkle line;
* section dynamics from the original song's energy (layers enter by level), fills and crashes at section changes;
* the mix: levels relative to the vocal, pans, reverb sends, sidechain pump, glue compression;
* optionally the song's original "other" stem underneath at a sampled level.

Then mastered to the YouTube loudness target with a true-peak ceiling. Every creative number comes from ``P`` and is
logged; ``descriptor`` summarises the categorical choices for the novelty / maximin layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from engine.audio import dsp, instruments
from engine.core.consts import (
    ARR_LEVELS,
    ARR_LUFS,
    ARR_ROUND_ROBIN,
    ARR_TAIL_S,
    ARR_TRUE_PEAK_DB,
    DB,
    EIGHTH_SWING_FROM,
    PITCH_CLASSES,
    QUAD,
    STEPS_PER_BAR,
    STEPS_PER_BEAT,
    TRIADS,
)
from engine.core.params import P, build_context
from engine.core.seedtree import SeedTree
from engine.core.variation import ParamLog
from engine.music.harmony import Harmony

ROOT = Path(__file__).resolve().parents[2]
GROOVES = ROOT / "catalog" / "arrange" / "grooves.yaml"
SR = dsp.SR
EPS = dsp.EPS
OCT = PITCH_CLASSES

COMP_INSTRUMENTS = ["epiano", "marimba", "uke", "organ", "steel", "kalimba", "harp", "clav", "vibes"]
COMP_RHYTHMS = {
    "quarters": "x...x...x...x...",
    "offbeat": "..x...x...x...x.",
    "tresillo": "x..x..x.x..x..x.",
    "eighths": "x.x.x.x.x.x.x.x.",
    "charleston": "x..x......x.....",
    "push": "x.....x.x.....x.",
    "strum": "x.x.xx.xx.x.xx.x",
    "hold": "x...............",
    "half": "x.......x.......",
}
ARP_RHYTHMS = {"arp8": "x.x.x.x.x.x.x.x.", "arp16": "xxxxxxxxxxxxxxxx", "arp_dotted": "x..x..x..x..x.x."}
ARP_ORDERS = ["up", "updown", "alberti", "down", "pinky"]
BASS_STYLES = ["root_quarters", "root_eighths", "root_fifth", "octave_bounce", "walk", "follow_kick", "syncopated",
               "whole"]
BASS_TONES = ["sub", "saw", "square", "pluck", "fm", "round"]
BED_TYPES = ["none", "strings", "warm_pad", "organ_pad", "choir"]
SPARKLE = ["none", "glock", "bell", "music_box", "chime"]
PERC_KINDS = ["shaker", "tamb", "rim"]
SPARSE_RHYTHMS = ("hold", "half", "quarters", "charleston", "push")


def _db(x: float) -> float:
    return float(dsp.db_to_amp(x))


def _rms(x: np.ndarray) -> float:
    a = np.abs(x if x.ndim == 1 else x.mean(axis=1))
    on = a > a.max() * dsp.ACTIVE_FRACTION if a.size else a
    return float(np.sqrt(np.mean(a[on] ** 2))) if np.any(on) else EPS


# ── the beat grid ─────────────────────────────────────────────────────────────
@dataclass
class Grid:
    beats: np.ndarray             # extended to cover 0 .. duration
    phase: int                    # beats[k] starts a bar when (k - phase) % 4 == 0
    duration: float
    first_real: int               # index of the first analysed beat inside ``beats``
    swing16: float = 0.0
    swing8: float = 0.0

    @classmethod
    def from_harmony(cls, h: Harmony) -> Grid:
        b = np.asarray(h.beats, float)
        ibi0, ibi1 = b[1] - b[0], b[-1] - b[-2]
        pre = []
        t = b[0] - ibi0
        while t > -ibi0:
            pre.append(t)
            t -= ibi0
        post = []
        t = b[-1] + ibi1
        while t < h.duration + ibi1 * QUAD:
            post.append(t)
            t += ibi1
        beats = np.concatenate([pre[::-1], b, post])
        return cls(beats, (h.bar_phase + len(pre)) % QUAD, h.duration, len(pre))

    def ibi(self, k: int) -> float:
        k = int(np.clip(k, 0, len(self.beats) - 2))
        return float(self.beats[k + 1] - self.beats[k])

    def t(self, k: int, step: int) -> float:
        """Time of 16th ``step`` (0..3) of beat k, swing applied."""
        sl = self.ibi(k) / STEPS_PER_BEAT
        t = self.beats[min(k, len(self.beats) - 1)] + step * sl
        if step % 2 == 1:
            t += self.swing16 * sl
        if step == 2:
            t += self.swing8 * sl * 2
        return float(t)

    def bar_of(self, k: int) -> int:
        return (k - self.phase) // QUAD

    def pos(self, k: int) -> int:
        return (k - self.phase) % QUAD

    def n_bars(self) -> int:
        return self.bar_of(len(self.beats) - 1) + 1


def _hits(pattern: str) -> list[tuple[int, str]]:
    return [(i, c) for i, c in enumerate(pattern) if c != "."]


# ── instruments ───────────────────────────────────────────────────────────────
class Kit:
    """Drum kit synthesised from sampled parameters, ``ARR_ROUND_ROBIN`` variants per hit."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.s: dict[str, list[np.ndarray]] = {}
        n = int(ARR_TAIL_S * SR)
        kick = dict(f_hi=P((90, 190), "kick_f_hi"), f_lo=P((38, 62), "kick_f_lo"), pitch_tau=P((0.012, 0.05), "kick_ptau"),
                    amp_tau=P((0.07, 0.18), "kick_atau"), click=P((0.05, 0.6), "kick_click"))
        sn = dict(tone_hz=P((150, 260), "snare_tone"), tone_tau=P((0.02, 0.09), "snare_ttau"),
                  noise_tau=P((0.05, 0.2), "snare_ntau"), noise_lo=P((700, 2500), "snare_lo"),
                  noise_hi=P((5000, 12000), "snare_hi"), mix=P((0.45, 0.85), "snare_mix"))
        cl = dict(spread=P((0.006, 0.013), "clap_spread"), tau=P((0.06, 0.2), "clap_tau"), lo=P((700, 1500), "clap_lo"),
                  hi=P((2500, 6000), "clap_hi"), bursts=P((3, 5), "clap_bursts", integer=True))
        hh = dict(base_hz=P((280, 520), "hat_base"), tau=P((0.02, 0.07), "hat_tau"), hp_hz=P((5500, 9500), "hat_hp"),
                  metal=P((0.2, 0.9), "hat_metal"))
        oh_tau = P((0.18, 0.5), "ohat_tau")
        sh = dict(rise=P((0.006, 0.025), "shaker_rise"), tau=P((0.03, 0.08), "shaker_tau"),
                  lo=P((3500, 6000), "shaker_lo"), hi=P((9000, 15000), "shaker_hi"))
        tom_f = P((90, 170), "tom_f")
        crash_tau = P((0.8, 1.8), "crash_tau")
        rim_f = P((900, 1900), "rim_f")
        jit = P((0.01, 0.05), "rr_jitter")

        def jj() -> float:
            return 1 + float(rng.uniform(-jit, jit))

        def vary(d: dict) -> dict:
            return {k: (v * jj() if isinstance(v, float) else v) for k, v in d.items()}
        rr = range(ARR_ROUND_ROBIN)
        self.s["kick"] = [dsp.kick(n // QUAD, rng=rng, **vary(kick)) for _ in rr]
        self.s["snare"] = [dsp.snare(n // QUAD, rng=rng, **vary(sn)) for _ in rr]
        self.s["clap"] = [dsp.clap(n // QUAD, rng=rng, **vary(cl)) for _ in rr]
        self.s["hat"] = [dsp.hat(n // QUAD, rng=rng, **vary(hh)) for _ in rr]
        self.s["ohat"] = [dsp.hat(n // QUAD * 2, rng=rng, **{**hh, "tau": oh_tau}) for _ in rr]
        self.s["shaker"] = [dsp.shaker(n // QUAD, rng=rng, **vary(sh)) for _ in rr]
        self.s["tamb"] = [0.5 * dsp.hat(n // QUAD, rng=rng, **{**hh, "tau": hh["tau"] * 2}) +
                          dsp.shaker(n // QUAD, rng=rng, **sh) * 0.5 for _ in rr]
        self.s["rim"] = [instruments.rim(rim_f * jj(), n // QUAD // QUAD) for _ in rr]
        self.s["tom_hi"] = [instruments.tom(tom_f, n // 2, True) for _ in rr]
        self.s["tom_lo"] = [instruments.tom(tom_f, n // 2, False) for _ in rr]
        self.s["crash"] = [instruments.crash(hh["base_hz"], crash_tau, n, rng) for _ in rr]
        self._i: dict[str, int] = {}

    def get(self, kind: str) -> np.ndarray:
        i = self._i.get(kind, 0)
        self._i[kind] = i + 1
        v = self.s[kind]
        return v[i % len(v)]


class Tonal:
    """A pitched instrument; tones cached per MIDI note (rendered once with a long tail, gated per note)."""

    def __init__(self, kind: str, rng: np.random.Generator, prefix: str):
        self.kind, self.rng, self.cache = kind, rng, {}
        q = prefix
        self.p = dict(
            a=P((0.002, 0.012), q + "attack"), bright=P((0.4, 1.0), q + "bright"), decay=P((0.4, 1.6), q + "decay"),
            ratio=P([1.0, 2.0, 3.0, 0.5], q + "fm_ratio"), index=P((0.6, 3.0), q + "fm_index"),
            itau=P((0.08, 0.6), q + "fm_itau"), detune=P((0.03, 0.18), q + "detune"),
            release=P((0.06, 0.35), q + "release"), cutoff=P((900, 4500), q + "cutoff"),
            damp=P((0.985, 0.997), q + "ks_damp"), drawbar=P((0.2, 0.8), q + "drawbar"),
            vib=P((4.0, 6.5), q + "vib_rate"), vib_d=P((0.002, 0.008), q + "vib_depth"),
            attack_slow=P((0.15, 0.6), q + "slow_attack"))

    def tone(self, midi: int) -> np.ndarray:
        if midi not in self.cache:
            y = instruments.tone(self.kind, float(dsp.midi_hz(midi)), self.p, self.rng)
            self.cache[midi] = (y / max(np.abs(y).max(), EPS)).astype(np.float32)
        return self.cache[midi]


# ── note events ───────────────────────────────────────────────────────────────
@dataclass
class Layer:
    name: str
    events: list = field(default_factory=list)      # (t, sample(np.ndarray), gain, gate_s | None)

    def add(self, t: float, s: np.ndarray, g: float, gate: float | None = None) -> None:
        self.events.append((t, s, g, gate))

    def render(self, n: int, release: float = dsp.NOTE_RELEASE_S, choke: bool = False) -> np.ndarray:
        """``choke``: each hit cuts the previous one (a drum is one membrane: no overlapping kick tails)."""
        y = np.zeros(n, np.float32)
        ev = sorted(self.events, key=lambda e: e[0])
        if choke:
            ev = [(t, s, g, (ev[i + 1][0] - t) if i + 1 < len(ev) else gate) for i, (t, s, g, gate) in enumerate(ev)]
        for t, s, g, gate in ev:
            i = int(round(t * SR))
            if i >= n or i + len(s) <= 0:
                continue
            seg = s
            if gate is not None:
                gl = max(0, int(gate * SR))                   # two hits at the same instant give gate 0 (never negative: that slices from the end)
                if gl < len(seg):
                    rl = int(release * SR)
                    seg = seg[: gl + rl].copy()
                    seg[gl:] *= np.exp(-np.arange(len(seg) - gl) / max(rl / QUAD, 1))
            a, b = max(i, 0), min(n, i + len(seg))
            part = seg[a - i: b - i]
            if b <= a or len(part) == 0:
                continue
            y[a:a + len(part)] += g * part
        return y


def _voicing(pcs: list[int], center: int, prev: list[int] | None, n_notes: int) -> list[int]:
    """Close voicing of the chord pitch classes near ``center``; chosen to move least from ``prev`` (voice leading)."""
    cands = []
    for inv in range(len(pcs)):
        order = pcs[inv:] + pcs[:inv]
        base = center - OCT
        notes = []
        cur = base
        for pc in (order * 2)[:n_notes]:
            m = cur + (pc - cur) % OCT
            notes.append(m)
            cur = m + 1
        for shift in (-OCT, 0, OCT):
            v = [x + shift for x in notes]
            if abs(np.mean(v) - center) <= OCT * 0.5 + 2:
                cands.append(v)
    if not cands:
        cands = [[center - OCT + (pc - center) % OCT for pc in pcs]]
    if prev is None:
        return min(cands, key=lambda v: abs(np.mean(v) - center))
    return min(cands, key=lambda v: sum(min(abs(a - b) for b in prev) for a in v) + 0.5 * abs(np.mean(v) - center))


def _bar_levels(energy: np.ndarray, grid: Grid, vocal_on: np.ndarray) -> np.ndarray:
    """Energy level 0..3 per bar from the original instrumental's loudness; intro / outro (no vocal) capped low."""
    nb = grid.n_bars()
    e = np.zeros(nb)
    for k in range(len(grid.beats) - 1):
        b = grid.bar_of(k)
        if 0 <= b < nb:
            e[b] = max(e[b], energy[k])
    q = np.quantile(e[e > 0], np.linspace(0, 1, ARR_LEVELS + 1)[1:-1]) if np.any(e > 0) else [0.0] * (ARR_LEVELS - 1)
    lv = np.searchsorted(q, e).astype(int)
    return np.clip(lv, 0, ARR_LEVELS - 1)


def _song_context(stems: Path, grid: Grid, v_on: np.ndarray):
    """Vocal stem, the original instrumental (for energy levels and tonal matching), per-bar levels, first sung beat."""
    voc, _ = sf.read(str(stems / "vocals.wav"), dtype="float32", always_2d=True)
    inst = sum(sf.read(str(stems / f"{s}.wav"), dtype="float32", always_2d=True)[0].mean(axis=1)
               for s in ("drums", "bass", "other"))
    nk = len(grid.beats)
    def seg_rms(k: int) -> float:
        seg = inst[int(grid.beats[k] * SR): int(grid.beats[min(k + 1, nk - 1)] * SR) + 1]
        return float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0      # beats past the song's end: silence
    energy = np.array([seg_rms(k) for k in range(nk)])
    levels = _bar_levels(energy, grid, v_on)
    first_vocal = float(grid.beats[int(np.argmax(v_on > 0.5))]) if np.any(v_on > 0.5) else 0.0
    return voc, len(voc), inst, levels, first_vocal


# ── the arranger ──────────────────────────────────────────────────────────────
@dataclass
class Arrangement:
    audio: np.ndarray               # (n, 2) float32 at SR, mastered
    descriptor: dict
    log: ParamLog
    notes: int
    backing: np.ndarray | None = None    # (n, 2) pre-master backing (for QA)
    drums: np.ndarray | None = None      # (n,) new kick (for the timing check)
    kick_times: list[float] = field(default_factory=list)


def arrange(stems: Path, h: Harmony, seed: int, log: ParamLog | None = None, say=print, plan_only: bool = False
            ) -> Arrangement:
    """``plan_only``: stop after the categorical choices (fast) - ``descriptor`` is filled, ``audio`` is empty."""
    log = log if log is not None else ParamLog()
    tree = SeedTree(seed)
    grid = Grid.from_harmony(h)
    grooves = yaml.safe_load(GROOVES.read_text(encoding="utf-8"))["families"]

    # per-beat helpers on the extended grid (beats outside the analysed range copy the nearest analysed beat)
    nk = len(grid.beats)
    real = np.clip(np.arange(nk) - grid.first_real, 0, len(h.beats) - 1)
    chords = [tuple(h.chords[i]) for i in real]
    v_on = np.array([h.vocal_on[i] for i in real])
    voc = np.zeros((0, 2), np.float32)
    inst = np.zeros(0, np.float32)
    n = 0
    levels = np.zeros(grid.n_bars(), int)
    first_vocal = 0.0
    if not plan_only:
        voc, n, inst, levels, first_vocal = _song_context(stems, grid, v_on)

    desc: dict = {}
    with build_context(tree.node("arrange/style"), log):
        fam_name = P(sorted(grooves), "groove_family")
        fam = grooves[fam_name]
        sw = P(tuple(fam["swing"]) if fam["swing"][1] > fam["swing"][0] else [fam["swing"][0]], "swing")
        if fam["swing"][1] > EIGHTH_SWING_FROM:
            grid.swing8 = sw * 0.5
        else:
            grid.swing16 = sw
        bar_cycle = P(["A", "AB", "AAAB", "AABB"], "bar_cycle")
        hat_density = P(["as_is", "eighths", "sixteenths", "quarters", "offbeats"], "hat_density")
        ghost_p = P((0.0, 0.35), "ghost_prob")
        kick_extra_p = P((0.0, 0.25), "kick_extra_prob")
        kick_drop_p = P((0.0, 0.15), "kick_drop_prob")
        human_ms = P((0.0, 4.0), "humanise_ms")
        vel_jit = P((0.03, 0.15), "velocity_jitter")
        acc, norm, ghost = P((0.95, 1.0), "vel_accent"), P((0.65, 0.85), "vel_normal"), P((0.2, 0.4), "vel_ghost")
        fill_every = P([QUAD, QUAD * 2, QUAD * QUAD], "fill_every_bars")
        fill_p = P((0.3, 1.0), "fill_prob")
        fill_kind = P(["snare_roll", "toms", "kick_snare", "stop"], "fill_kind")
        crash_on_change = P.flag("crash_on_change")
        crash_vel, fill_vel = P((0.4, 0.75), "crash_vel"), P((0.6, 0.95), "fill_vel")
        hat_off_vel = P((0.45, 0.8), "hat_offbeat_vel")
        legato = P((0.7, 0.97), "bass_legato")
        perc_kind = P(PERC_KINDS, "perc_kind")
        lv_kick, lv_snare = P([0, 1], "level_kick"), P([0, 1, 2], "level_snare")
        lv_hat, lv_perc = P([0, 1, 2], "level_hat"), P([1, 2, 3], "level_perc")
        intro_style = P(["full", "no_drums", "kick_only", "hats_only"], "intro_style")
        desc.update(groove=fam_name, swing=round(sw, 3), cycle=bar_cycle, hats=hat_density, fill=fill_kind,
                    perc=perc_kind, intro=intro_style)
    with build_context(tree.node("arrange/kit"), log):
        kit = Kit(tree.node("arrange/kit").rng) if not plan_only else None
    with build_context(tree.node("arrange/bass"), log):
        bass_style = P(BASS_STYLES, "bass_style")
        bass_tone = P(BASS_TONES, "bass_tone")
        bass_lo = P((31, 41), "bass_register", integer=True)
        lv_bass = P([0, 1], "level_bass")
        bass_inst = Tonal(bass_tone, tree.node("arrange/bass").rng, "b_")
        desc.update(bass=f"{bass_style}/{bass_tone}")
    with build_context(tree.node("arrange/comp"), log):
        comp_kind = P(COMP_INSTRUMENTS, "comp_instrument")
        comp_mode = P(["rhythm", "arp"], "comp_mode")
        comp_rhythm = P(sorted(COMP_RHYTHMS), "comp_rhythm") if comp_mode == "rhythm" else P(sorted(ARP_RHYTHMS),
                                                                                             "arp_rhythm")
        arp_order = P(ARP_ORDERS, "arp_order")
        comp_center = P((57, 69), "comp_center", integer=True)
        comp_notes = P([3, QUAD], "comp_voices")
        comp_inst = Tonal(comp_kind, tree.node("arrange/comp").rng, "c_")
        comp_gate = P((0.3, 0.95), "comp_gate")
        arp_vel = P((0.6, 0.9), "arp_vel")
        strum_s = P((0.006, 0.02), "strum_s")
        desc.update(comp=f"{comp_kind}/{comp_mode}:{comp_rhythm}" + (f"/{arp_order}" if comp_mode == "arp" else ""))
    with build_context(tree.node("arrange/bed"), log):
        # a sparse chord part needs a sustained bed under the vocal (no thin, empty-sounding arrangements)
        sparse = comp_mode == "rhythm" and comp_rhythm in SPARSE_RHYTHMS
        bed_kind = P([b for b in BED_TYPES if b != "none"] if sparse else BED_TYPES, "bed")
        bed_center = P((52, 64), "bed_center", integer=True)
        lv_bed = P([0, 1, 2], "level_bed")
        bed_inst = Tonal(bed_kind, tree.node("arrange/bed").rng, "p_") if bed_kind != "none" else None
        desc.update(bed=bed_kind)
    with build_context(tree.node("arrange/sparkle"), log):
        sp_kind = P(SPARKLE, "sparkle")
        sp_pattern = P(["x.......x.......", "..x.....", "x..x..x.", "....x.......x..x", "x...x...x...x..."],
                       "sparkle_rhythm")
        sp_prob = P((0.3, 0.9), "sparkle_prob")
        sp_center = P((76, 86), "sparkle_center", integer=True)
        lv_sp = P([2, 3], "level_sparkle")
        sp_inst = Tonal(sp_kind, tree.node("arrange/sparkle").rng, "s_") if sp_kind != "none" else None
        desc.update(sparkle=sp_kind)
    if plan_only:
        return Arrangement(audio=np.zeros((0, 2), np.float32), descriptor=desc, log=log, notes=0)

    rng = tree.node("arrange/perform").rng
    L = {k: Layer(k) for k in ("kick", "snare", "hat", "perc", "fx", "bass", "comp", "bed", "sparkle")}

    def hum(t: float) -> float:
        return t + rng.normal(0.0, human_ms * dsp.MS) if human_ms > 0 else t

    def vel(c: str) -> float:
        base = acc if c == "x" else ghost if c == "g" else norm
        return float(np.clip(base * (1 + rng.normal(0, vel_jit)), ghost * 0.5, 1.0))

    bars = fam["bars"]
    cyc = {"A": [0], "AB": [0, 1], "AAAB": [0, 0, 0, 1], "AABB": [0, 0, 1, 1]}[bar_cycle]
    prev_voicing: list[int] | None = None
    prev_level = -1
    nbars = grid.n_bars()
    for bar in range(-1, nbars):
        k0 = grid.phase + bar * QUAD
        lv = int(levels[bar]) if 0 <= bar < nbars else 0
        t_bar = grid.t(max(k0, 0), 0)
        if t_bar > grid.duration:
            break
        intro = t_bar + grid.ibi(max(k0, 0)) * QUAD <= first_vocal
        pat = bars[cyc[bar % len(cyc)] % len(bars)]
        is_fill = ((bar + 1) % fill_every == 0 and rng.random() < fill_p) or \
            (0 <= bar + 1 < nbars and levels[bar + 1] > lv and rng.random() < fill_p)
        if crash_on_change and lv > prev_level and bar >= 0 and not intro:
            L["fx"].add(t_bar, kit.get("crash"), crash_vel)
        prev_level = lv
        drums_on = not intro or intro_style != "no_drums"
        for step in range(STEPS_PER_BAR):
            k = k0 + step // STEPS_PER_BEAT
            if k < 0 or k >= nk - 1:
                continue
            t = grid.t(k, step % STEPS_PER_BEAT)
            if t < 0 or t > grid.duration:
                continue
            fill_zone = is_fill and step >= STEPS_PER_BAR - STEPS_PER_BEAT
            if drums_on:
                if fill_zone and fill_kind != "stop":
                    if fill_kind == "snare_roll":
                        L["snare"].add(hum(t), kit.get("snare"), 0.5 + 0.5 * (step % STEPS_PER_BEAT) / STEPS_PER_BEAT)
                    elif fill_kind == "toms" and step % 2 == 0:
                        L["perc"].add(hum(t), kit.get("tom_hi" if step % QUAD < 2 else "tom_lo"), fill_vel)
                    elif fill_kind == "kick_snare":
                        L["kick" if step % 2 == 0 else "snare"].add(hum(t), kit.get("kick" if step % 2 == 0 else "snare"),
                                                                   fill_vel)
                    continue
                if fill_zone and fill_kind == "stop":
                    continue
                for voice, layer, lvmin in (("kick", "kick", lv_kick), ("snare", "snare", lv_snare),
                                            ("clap", "snare", lv_snare)):
                    c = pat.get(voice, "." * STEPS_PER_BAR)[step]
                    if intro and intro_style == "hats_only":
                        break
                    if intro and intro_style == "kick_only" and voice != "kick":
                        continue
                    if lv < lvmin:
                        continue
                    if c == "." and voice == "kick" and step % 2 == 0 and rng.random() < kick_extra_p:
                        c = "g"
                    if c == "." and voice != "kick" and step % 2 == 1 and rng.random() < ghost_p * 0.5:
                        c = "g"
                    if c != "." and voice == "kick" and c != "x" and rng.random() < kick_drop_p:
                        c = "."
                    if c != ".":
                        L[layer].add(t if voice == "kick" else hum(t), kit.get(voice), vel(c))
                hp = pat.get("hat", "." * STEPS_PER_BAR)
                hc = {"as_is": hp[step], "eighths": "o" if step % 2 == 0 else ".", "sixteenths": "o",
                      "quarters": "o" if step % STEPS_PER_BEAT == 0 else ".",
                      "offbeats": "o" if step % STEPS_PER_BEAT == 2 else "."}[hat_density]
                if hc != "." and lv >= lv_hat and not (intro and intro_style == "kick_only"):
                    open_hat = step % STEPS_PER_BEAT == 2 and "ohat" in kit.s and rng.random() < ghost_p * 0.5
                    L["hat"].add(hum(t), kit.get("ohat" if open_hat else "hat"),
                                 vel(hc) * (1 if step % 2 == 0 else hat_off_vel))
                for pk in PERC_KINDS:
                    c = pat.get(pk, ".")[step] if pk in pat else "."
                    if pk == perc_kind and c == "." and step % 2 == 1 and rng.random() < ghost_p:
                        c = "g"
                    if c != "." and lv >= lv_perc and not intro:
                        L["perc"].add(hum(t), kit.get(pk), vel(c))
        # ── harmony layers, per beat ──
        for b in range(QUAD):
            k = k0 + b
            if k < 0 or k >= nk - 1:
                continue
            r, q = chords[k]
            if r < 0:
                continue
            pcs = [(r + i) % OCT for i in TRIADS[q]]
            new_chord = k == 0 or chords[k - 1] != chords[k] or b == 0
            ibi = grid.ibi(k)
            # bass
            if lv >= lv_bass and not (intro and intro_style in ("hats_only",)):
                root = bass_lo + (r - bass_lo) % OCT
                fifth = root + TRIADS[q][2]
                seq: list[tuple[int, int, float]] = []          # (step, midi, length in beats)
                if bass_style == "root_quarters":
                    seq = [(0, root, legato)]
                elif bass_style == "root_eighths":
                    seq = [(0, root, legato * 0.5), (2, root, legato * 0.5)]
                elif bass_style == "root_fifth":
                    seq = [(0, root if b % 2 == 0 else fifth, legato)]
                elif bass_style == "octave_bounce":
                    seq = [(0, root, legato * 0.5), (2, root + OCT, legato * 0.5)]
                elif bass_style == "walk":
                    nxt = chords[min(k + 1, nk - 1)][0]
                    tones = [root, root + TRIADS[q][1], fifth, bass_lo + (nxt - bass_lo) % OCT - 1]
                    seq = [(0, tones[b % QUAD], legato)]
                elif bass_style == "follow_kick":
                    kp = pat.get("kick", "x...")
                    seq = [(s, root, legato * 0.5) for s in range(STEPS_PER_BEAT) if kp[b * STEPS_PER_BEAT + s] != "."]
                elif bass_style == "syncopated":
                    seq = [(0, root, legato * 0.5), (3, root if b % 2 else fifth, legato / QUAD)] if b % 2 == 0 else [(2, root, legato * 0.5)]
                elif bass_style == "whole" and new_chord:
                    seq = [(0, root, legato * QUAD)]
                for s, m, ln in seq:
                    L["bass"].add(hum(grid.t(k, s)), bass_inst.tone(m), vel("o"), ln * ibi)
            # comp
            if not (intro and intro_style == "hats_only"):
                v = _voicing(pcs, comp_center, prev_voicing, comp_notes)
                prev_voicing = v
                patt = (COMP_RHYTHMS.get(comp_rhythm) or ARP_RHYTHMS[comp_rhythm])
                for s in range(STEPS_PER_BEAT):
                    c = patt[b * STEPS_PER_BEAT + s]
                    if c == ".":
                        continue
                    t = hum(grid.t(k, s))
                    if comp_mode == "arp":
                        idx = b * STEPS_PER_BEAT + s
                        order = {"up": v, "down": v[::-1], "updown": v + v[-2:0:-1],
                                 "alberti": [v[0], v[-1], v[len(v) // 2], v[-1]],
                                 "pinky": [v[0], v[-1], v[1], v[-1]]}[arp_order]
                        L["comp"].add(t, comp_inst.tone(order[idx % len(order)]), vel("o") * arp_vel, comp_gate * ibi)
                    else:
                        strum = strum_s if comp_kind in ("uke", "harp") else 0.0
                        gate = comp_gate * ibi * (QUAD if comp_rhythm == "hold" else 2 if comp_rhythm == "half" else 1)
                        for j, m in enumerate(v if (s % 2 == 0 or comp_kind != "uke") else v[::-1]):
                            L["comp"].add(t + j * strum, comp_inst.tone(m), vel("x" if s == 0 else "o") / len(v), gate)
            # bed
            if bed_inst is not None and new_chord and lv >= lv_bed and not intro:
                span = 1
                while k + span < nk - 1 and chords[k + span] == chords[k] and grid.pos(k + span) != 0:
                    span += 1
                for m in _voicing(pcs, bed_center, None, 3):
                    L["bed"].add(grid.t(k, 0), bed_inst.tone(m), 1.0 / 3, span * ibi)
            # sparkle
            if sp_inst is not None and lv >= lv_sp and not intro:
                for s in range(STEPS_PER_BEAT):
                    c = sp_pattern[(b * STEPS_PER_BEAT + s) % len(sp_pattern)]
                    if c != "." and rng.random() < sp_prob:
                        m = sp_center + (pcs[int(rng.integers(0, len(pcs)))] - sp_center) % OCT
                        L["sparkle"].add(hum(grid.t(k, s)), sp_inst.tone(m), vel("o"), ibi)
    # ending: last chord rings, crash
    t_end = min(grid.duration, float(grid.beats[min(grid.first_real + len(h.beats) - 1, nk - 1)]))
    L["fx"].add(t_end, kit.get("crash"), 0.5)

    notes = sum(len(x.events) for x in L.values())
    say(f"  arrange: {desc}  ({notes} notes)")
    return _mix(L, voc, stems, tree, log, desc, notes, n, inst)


def _mix(L: dict, voc: np.ndarray, stems: Path, tree: SeedTree, log: ParamLog, desc: dict, notes: int, n: int,
         orig_inst: np.ndarray,
         ) -> Arrangement:
    with build_context(tree.node("arrange/mix"), log):
        rel = {"kick": P((-4.0, -0.5), "lvl_kick"), "snare": P((-7.0, -2.5), "lvl_snare"),
               "hat": P((-17.0, -10.0), "lvl_hat"), "perc": P((-18.0, -11.0), "lvl_perc"),
               "fx": P((-16.0, -10.0), "lvl_fx"), "bass": P((-6.0, -2.0), "lvl_bass"),
               "comp": P((-9.0, -4.5), "lvl_comp"), "bed": P((-16.0, -10.0), "lvl_bed"),
               "sparkle": P((-17.0, -11.0), "lvl_sparkle")}
        pans = {"kick": 0.0, "snare": P((-0.12, 0.12), "pan_snare"), "hat": P((-0.45, 0.45), "pan_hat"),
                "perc": P((-0.5, 0.5), "pan_perc"), "fx": 0.0, "bass": 0.0, "comp": P((-0.3, 0.3), "pan_comp"),
                "bed": 0.0, "sparkle": P((-0.4, 0.4), "pan_sparkle")}
        sends = {"snare": P((0.05, 0.3), "rev_snare"), "comp": P((0.1, 0.45), "rev_comp"), "bed": P((0.3, 0.7), "rev_bed"),
                 "sparkle": P((0.3, 0.7), "rev_sparkle"), "perc": P((0.05, 0.25), "rev_perc"),
                 "fx": P((0.1, 0.3), "rev_fx")}
        room, damp, width = P((0.4, 0.85), "rev_room"), P((0.2, 0.6), "rev_damp"), P((0.6, 1.0), "rev_width")
        pump = P((0.0, 0.28), "sidechain_depth")
        pump_rel = P((0.08, 0.22), "sidechain_release")
        chorus_comp = P.flag("chorus_comp")
        keep_other = P((0.0, 1.0), "orig_other_keep") < P((0.15, 0.45), "orig_other_odds")
        other_db = P((-15.0, -8.0), "lvl_orig_other")
        other_hp = P((150.0, 450.0), "orig_other_hp")
        glue_thr, glue_ratio = P((-16.0, -8.0), "glue_threshold"), P((1.5, 2.5), "glue_ratio")
        voc_air = P((0.0, 2.0), "vocal_air_db")
        match = P((0.6, 0.95), "tone_match_amount")
        sub_hp = P((28.0, 38.0), "sub_highpass")
        air_hz = P((7000.0, 11000.0), "vocal_air_hz")
        bass_top = P((3500.0, 7000.0), "bass_lowpass")
        chorus = (P((0.4, 1.2), "chorus_rate"), P((1.5, 4.0), "chorus_ms"), P((0.25, 0.5), "chorus_mix"))
        glue_att, glue_rel = P((0.005, 0.03), "glue_attack"), P((0.08, 0.3), "glue_release")
        desc.update(orig_other=bool(keep_other), pump=round(pump, 2))
    vref = _rms(voc)
    bus = np.zeros((n, 2), np.float32)
    rev_in = np.zeros(n, np.float32)
    rendered = {k: L[k].render(n, choke=k in ("kick", "hat")) for k in L}
    kick_sig = rendered["kick"]
    for k, y in rendered.items():
        if not np.any(y):
            continue
        y = y * (vref * _db(rel[k]) / _rms(y))
        if k in ("bass", "bed", "comp") and pump > 0 and np.any(kick_sig):
            y = dsp.duck(y, kick_sig, pump, pump_rel)
        if k == "bass":
            y = dsp.lowpass(y, bass_top)
        if k in sends:
            rev_in += sends[k] * y
        st = dsp.chorus(y, *chorus) if (k == "comp" and chorus_comp) else dsp.pan(y, pans[k])
        bus += st.astype(np.float32)
    bus = dsp.compress(bus, DB * np.log10(np.abs(bus).max() + EPS) + glue_thr * 0.5, glue_ratio, glue_att, glue_rel)
    if np.any(rev_in):
        bus += dsp.reverb(rev_in, room, damp, width).astype(np.float32)
    bus = dsp.highpass(bus.T, sub_hp, order=QUAD).T                       # no rumble below the kick / bass fundamentals
    bus = dsp.tone_match(bus, orig_inst[:n], match).astype(np.float32)
    if keep_other:
        o, _ = sf.read(str(stems / "other.wav"), dtype="float32", always_2d=True)
        o = dsp.highpass(o[:n].T, other_hp).T
        bus[: len(o)] += (o * (vref * _db(other_db) / _rms(o)))[:n].astype(np.float32)
    v = voc
    if voc_air > 0:
        v = np.stack([dsp.shelf(voc[:, c], air_hz, voc_air, True) for c in range(voc.shape[1])], axis=1)
    mix = bus + v.astype(np.float32)
    out = dsp.master(mix.astype(np.float64), ARR_LUFS, ARR_TRUE_PEAK_DB)
    return Arrangement(audio=out, descriptor=desc, log=log, notes=notes, backing=bus,
                       drums=rendered["kick"],
                       kick_times=sorted(e[0] for e in L["kick"].events))
