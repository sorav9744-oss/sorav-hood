"""Dance scene (spec 15.3-15.5): a cast of procedural kids dancing on a stage to the song - used for the intro, the A-Z recital and the
outro. Same renderer API as ``Block3D`` (``render`` / ``render_nv12`` / ``release``; frame = local frame of the segment), and every frame
is a pure function of (plan, frame): poses come from the choreography, eyes from a simulation run once from frame 0."""
from __future__ import annotations

import dataclasses

import numpy as np

from engine.core.consts import ARMSPAN_HALF, CAND_K, EPS, FPS, MAX_SEED, RGBA
from engine.core.curves import bezier_ease, pulse
from engine.core.params import P, build_context
from engine.core.seedtree import SeedTree
from engine.core.variation import ParamLog
from engine.creative.camera import CAMERA_SPEC, cam_at
from engine.creative.cast3d import Dancer, pick_cast
from engine.creative.dance import Choreo, plan_choreo
from engine.creative.director import draw_caption, pick_genome
from engine.creative.kid import KID_SPEC, Kid
from engine.creative.look import draw_look
from engine.creative.stage import make_stage
from engine.geom.text import font_paths
from engine.render.eyes3d import EyeRig
from engine.render.gl import GL
from engine.render.letters3d import Placed, stage_scene
from engine.render.textquad import make_texture
from engine.render.toy import Lights, ToyRenderer
from engine.render.yuv import YuvPacker
from engine.unique import genome as G
from engine.unique.store import choose


class DanceScene:
    def __init__(self, tr: ToyRenderer, tree: SeedTree, log: ParamLog | None, gl_a: GL, gl_b: GL, mm, stage_g: dict, f0: int, f1: int,
                 key: str = "video/dance", n_kids: int | None = None, title: str = "", kid_hist: np.ndarray | None = None):
        self.tr, self.mm, self.gl_a, self.gl_b = tr, mm, gl_a, gl_b
        self.f0, self.n = f0, f1 - f0
        self.t0, self.t1 = f0 / FPS, f1 / FPS
        ctx = tr.ctx
        node = tree.node(key)
        with build_context(node.child("stagebuild"), log):
            self.stage0, self.pal = make_stage(stage_g)
            self.n_kids = n_kids or P((3, 6), "n_kids", integer=True)
            self.kid_scale = P((1.5, 1.9), "kid_scale")
            self.frame_margin = P((1.12, 1.3), "margin")
            self.cam_height = P((0.55, 0.75), "cam.h")
            self.dist_k = P((1.0, 1.25), "cam.dist")
            self.light_orbit, self.light_rate = P((0.1, 0.5), "lorb"), P((0.5, 1.4), "lrate")
        self.camera_g = pick_genome(CAMERA_SPEC, node.child("camera"), np.zeros((0, CAMERA_SPEC.dim)), None, log)
        with build_context(node.child("look"), log):
            self.look = draw_look("look")
        self.kids: list[Kid] = []
        self.dancers: list[Dancer] = []
        crng0 = node.child("cast3d").rng
        cast = pick_cast(crng0, min(self.n_kids, int(crng0.integers(3, 6))))  # real rigged 3D characters (assets/characters), 3-5 of them
        if cast:
            self.n_kids = len(cast)
        else:                                                                 # fallback: the procedural toy kids
            hist = kid_hist if kid_hist is not None else np.zeros((0, KID_SPEC.dim))
            for i in range(self.n_kids):
                g, _d = choose(KID_SPEC, node.child(f"cast{i}").rng, hist, None, CAND_K)
                hist = np.vstack([hist, G.encode(KID_SPEC, g)[None, :]])
                with build_context(node.child(f"kid{i}"), log):
                    self.kids.append(Kid(tr, g))
        self.choreo: Choreo = plan_choreo(mm.beatmap, lambda t: float(mm.energy_at(t)), self.t0, self.t1, self.n_kids, node.child("choreo"), log)
        if cast:
            crng = node.child("cast3d.moves").rng
            self.dancers = [Dancer(tr, name, np.random.default_rng(int(crng.integers(1, MAX_SEED))), mm.beatmap,
                                   lambda t: float(mm.energy_at(t)), self.t0, self.t1) for name in cast]
        # framing: pull the camera back until the widest formation and the tallest kid fit the frame
        self.spread = 1.2 if self.dancers else 1.0                     # the 3D cast is wider than the toy kids
        half_w = max(abs(x) for form in self.choreo.forms for x, _z, _y in form) * self.spread + ARMSPAN_HALF * (1.15 if self.dancers else 1.0)
        tall = max([k.height for k in self.kids] + [d.height for d in self.dancers])
        fov = np.radians(self.camera_g["fov"] + self.camera_g["fov_breathe"] + self.camera_g["punch_deg"])
        need = max(half_w * self.kid_scale / (np.tan(fov / 2) * gl_a.W / gl_a.H), tall * self.kid_scale / (2 * np.tan(fov / 2))) * self.frame_margin
        self.camera_g = {**self.camera_g, "dist": float(need) * self.dist_k, "look_y": tall * self.kid_scale * 0.5, "height": tall * self.kid_scale * self.cam_height}
        # root-height tracks -> pupil accelerations (eyes slosh when the kid bounces); the 3D cast has its own eyes
        self.tracks = np.zeros((len(self.kids), self.n + 2))
        for i, kid in enumerate(self.kids):
            for f in range(self.n + 2):
                pose, _pos = self.choreo.pose(i, (f0 + f) / FPS)
                self.tracks[i, f] = kid.fk(pose)[1]
        rng = np.random.default_rng(np.random.SeedSequence(tree.seed, spawn_key=(f0,)))
        self.rigs = [EyeRig(np.random.default_rng(int(rng.integers(1, MAX_SEED))), self.n, self._accel(i), k.eye_style, FPS, k.eye_style.blink_min)
                     for i, k in enumerate(self.kids)]
        self.title = None
        if title:
            with build_context(node.child("title"), log):
                cap = draw_caption("title", self.pal["accents"])
                self.title_w = P((0.55, 0.8), "w")
                self.title_y = P((0.55, 0.75), "y")
                self.title_beats = P((2, 4), "beats", integer=True)
                self.title_bez = (P((0.2, 0.4), "b1"), P((0.8, 1.4), "b2"), P((0.5, 0.7), "b3"), P((1.0, 1.4), "b4"))
            font = next(p for p in font_paths() if p.stem == cap.font)
            self.title_tex, self.title_aspect = make_texture(ctx, [(title, cap.colors[0])], cap.px, font, cap.stroke)
            self.title = title
            self.title_t = float(mm.beatmap.next_downbeat(self.t0))
        self.W, self.H = gl_a.W, gl_a.H
        self.out_tex = ctx.texture((self.W, self.H), RGBA)
        self.out_fbo = ctx.framebuffer([self.out_tex])
        self._buf = np.empty((self.H, self.W, RGBA), np.uint8)
        self.yuv = YuvPacker(ctx, self.W, self.H)
        self.beat_f = FPS * float(mm.beatmap.ibi_at(self.t0))

    def _accel(self, i: int):
        tr = self.tracks[i]

        def acc(f: int) -> tuple[float, float]:
            f = int(np.clip(f, 1, self.n))
            return 0.0, float(tr[f + 1] - 2 * tr[f] + tr[f - 1])
        return acc

    # ── frame ───────────────────────────────────────────────────────────────
    def _stage(self, f: int) -> object:
        t = (self.f0 + f) / FPS
        bm = self.mm.beatmap
        beat_f = FPS * float(bm.ibi_at(t))
        since = float(bm.phase(t)) * beat_f
        kick = pulse(since, self.camera_g["accent_decay"])
        eye, target, fov, roll = cam_at(self.camera_g, f, self.n, beat_f, kick)
        s = dataclasses.replace(self.stage0)
        s.t = t
        s.eye, s.target, s.fov, s.roll = tuple(eye), tuple(target), fov, roll
        l0 = self.stage0.lights
        s.lights = Lights(key_dir=(l0.key_dir[0] + self.light_orbit * np.sin(t * self.light_rate), *l0.key_dir[1:]), key_col=l0.key_col,
                          fill_col=l0.fill_col, sky=l0.sky, ground=l0.ground)
        return s

    def _items(self, f: int) -> list[Placed]:
        t = (self.f0 + f) / FPS
        mouth = int(self.mm.sing_level(t))
        items = []
        for i, d in enumerate(self.dancers):
            pose, (x, z, yaw) = self.choreo.pose(i, t)
            sc = self.kid_scale * d.size
            items.append(Placed(d.parts_at(t), ((x * self.spread + pose.get("sway", 0.0)) * self.kid_scale,
                                                max(0.0, pose.get("hop", 0.0)) * sc * 0.6, z * self.spread * self.kid_scale),
                                yaw=yaw * 0.5 + d.yaw_off, scale_=sc))
        for i in range(len(self.kids)):
            kid = self.kids[i]
            pose, (x, z, yaw) = self.choreo.pose(i, t)
            joints, root_y = kid.fk(pose)
            parts = kid.parts_at(pose, f, self.rigs[i], mouth, joints)
            items.append(Placed(parts, ((x + pose.get("sway", 0.0)) * self.kid_scale, root_y * self.kid_scale, z * self.kid_scale), yaw=yaw,
                                scale_=self.kid_scale))
        return items

    def render_nv12(self, f: int) -> np.ndarray:
        self._compose(f)
        return self.yuv.pack(self.out_tex)

    def render(self, f: int) -> np.ndarray:
        self._compose(f)
        self.out_fbo.read_into(self._buf, components=RGBA, alignment=1)
        return self._buf

    def _compose(self, f: int) -> None:
        tr, ga, gb = self.tr, self.gl_a, self.gl_b
        f = int(np.clip(f, 0, self.n - 1))
        tr.set_look(self.look)
        st = self._stage(f)
        ga.begin((*st.bot, 1.0))
        stage_scene(tr, st, self._items(f))
        if self.title:
            t = (self.f0 + f) / FPS
            u = (t - self.title_t) / max(float(self.mm.beatmap.ibi_at(t)) * self.title_beats, EPS)
            if u > 0.0:
                val = bezier_ease(*self.title_bez, float(np.clip(u, 0.0, 1.0)))
                tr.draw_overlay(self.title_tex, 0.0, self.title_y, self.title_w * val, self.title_w * val / self.title_aspect * (ga.W / ga.H), 1.0, 0.0)
        ga.end()
        tr.composite(ga.tex, gb.tex, 0.0, 0, self.out_fbo, 0.0)

    def release(self) -> None:
        for k in self.kids:
            k.release()
        for d in self.dancers:
            d.release()
        if self.title:
            self.title_tex.release()
        self.yuv.release()
        self.out_fbo.release()
        self.out_tex.release()


__all__ = ["DanceScene"]
