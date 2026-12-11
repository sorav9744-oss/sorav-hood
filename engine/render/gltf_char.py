"""Animated glTF (.glb) characters: load, sample skeletal animations, skin on the CPU, hand back a ``Mesh`` per frame.

Only what the Quaternius cast uses: triangle primitives, POSITION / NORMAL / JOINTS_0 / WEIGHTS_0 / TEXCOORD_0 / COLOR_0, material base
colour factor + base colour texture (baked to vertex colours: these models use flat palette textures), node TRS, skins, and
LINEAR / STEP / CUBICSPLINE animation samplers. Everything is a pure function of (animation, time), so frames can be rendered in any order.

The model is normalised once from its idle pose: height 1.0, feet on y = 0, centred on x / z, facing +z.
"""
from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from engine.geom.mesh import Mesh

_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_NORM = {np.int8: 127.0, np.uint8: 255.0, np.int16: 32767.0, np.uint16: 65535.0}


def _q2m(q: np.ndarray) -> np.ndarray:
    """(..., 4) quaternions (x, y, z, w) -> (..., 3, 3)."""
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z); m[..., 0, 1] = 2 * (x * y - z * w); m[..., 0, 2] = 2 * (x * z + y * w)  # noqa: E702
    m[..., 1, 0] = 2 * (x * y + z * w); m[..., 1, 1] = 1 - 2 * (x * x + z * z); m[..., 1, 2] = 2 * (y * z - x * w)  # noqa: E702
    m[..., 2, 0] = 2 * (x * z - y * w); m[..., 2, 1] = 2 * (y * z + x * w); m[..., 2, 2] = 1 - 2 * (x * x + y * y)  # noqa: E702
    return m


def _trs(t, r, s) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = _q2m(np.asarray(r, float)) * np.asarray(s, float)[None, :]
    m[:3, 3] = t
    return m


def _nlerp(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    if float(np.dot(a, b)) < 0.0:
        b = -b
    q = a * (1.0 - u) + b * u
    return q / max(float(np.linalg.norm(q)), 1e-12)


@dataclass
class Channel:
    node: int
    path: str                    # translation | rotation | scale
    times: np.ndarray
    values: np.ndarray           # (K, 3|4)
    interp: str

    def sample(self, t: float) -> np.ndarray:
        ts = self.times
        if t <= ts[0]:
            return self.values[0]
        if t >= ts[-1]:
            return self.values[-1]
        i = int(np.searchsorted(ts, t, side="right")) - 1
        if self.interp == "STEP":
            return self.values[i]
        u = float((t - ts[i]) / max(ts[i + 1] - ts[i], 1e-9))
        a, b = self.values[i], self.values[i + 1]
        return _nlerp(a, b, u) if self.path == "rotation" else a * (1.0 - u) + b * u


@dataclass
class Anim:
    name: str
    duration: float
    channels: list[Channel]


@dataclass
class Prim:
    node: int
    skin: int | None
    pos: np.ndarray
    nrm: np.ndarray
    col: np.ndarray
    joints: np.ndarray | None
    weights: np.ndarray | None
    idx: np.ndarray


@dataclass
class Character:
    name: str
    rest: list[tuple[np.ndarray, np.ndarray, np.ndarray]]        # per node (t, r, s)
    parent: list[int]
    order: list[int]                                               # parents before children
    skins: list[tuple[list[int], np.ndarray]]                      # (joint nodes, inverse bind matrices)
    prims: list[Prim]
    anims: dict[str, Anim]
    norm: np.ndarray = field(default_factory=lambda: np.eye(4))   # model -> normalised space
    idx: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.uint32))
    col: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))

    # ── pose ────────────────────────────────────────────────────────────────
    def local_trs(self, anim: str | None, t: float) -> list[list[np.ndarray]]:
        loc = [[r[0].copy(), r[1].copy(), r[2].copy()] for r in self.rest]
        a = self.anims.get(anim) if anim else None
        if a is not None:
            tt = t % a.duration if a.duration > 0 else 0.0
            for ch in a.channels:
                loc[ch.node][{"translation": 0, "rotation": 1, "scale": 2}[ch.path]] = ch.sample(tt)
        return loc

    @staticmethod
    def blend(a: list, b: list, u: float) -> list:
        if u <= 0.0:
            return a
        if u >= 1.0:
            return b
        return [[x[0] * (1 - u) + y[0] * u, _nlerp(x[1], y[1], u), x[2] * (1 - u) + y[2] * u] for x, y in zip(a, b)]

    def globals_(self, loc: list) -> list[np.ndarray]:
        g: list[np.ndarray | None] = [None] * len(loc)
        for n in self.order:
            m = _trs(*loc[n])
            g[n] = m if self.parent[n] < 0 else g[self.parent[n]] @ m
        return g  # type: ignore[return-value]

    def mesh(self, loc: list) -> Mesh:
        """Skinned mesh (normalised space) for local transforms ``loc``."""
        g = self.globals_(loc)
        P, N = [], []
        for p in self.prims:
            if p.skin is not None and p.joints is not None:
                jn, ibm = self.skins[p.skin]
                J = np.stack([g[j] for j in jn]) @ ibm                                  # (J, 4, 4)
                M = np.einsum("nk,nkij->nij", p.weights, J[p.joints])                   # (N, 4, 4)
            else:
                M = np.broadcast_to(g[p.node], (len(p.pos), 4, 4))
            M = self.norm[None] @ M
            P.append(np.einsum("nij,nj->ni", M[:, :3, :3], p.pos) + M[:, :3, 3])
            n = np.einsum("nij,nj->ni", M[:, :3, :3], p.nrm)
            N.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9))
        return Mesh(np.vstack(P).astype(np.float32), self.idx, np.vstack(N).astype(np.float32), self.col)

    def anim_names(self) -> list[str]:
        return list(self.anims)


def _image_rgb(gl: dict, bin_: bytes, img_i: int) -> np.ndarray | None:
    from PIL import Image
    im = gl["images"][img_i]
    if "bufferView" not in im:
        return None
    bv = gl["bufferViews"][im["bufferView"]]
    data = bin_[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"), np.float32) / 255.0


def _lin_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


@lru_cache(maxsize=64)
def load(path: str) -> Character:
    b = Path(path).read_bytes()
    jlen = struct.unpack_from("<I", b, 12)[0]
    gl = json.loads(b[20:20 + jlen])
    off = 20 + jlen
    bin_ = b[off + 8: off + 8 + struct.unpack_from("<I", b, off)[0]] if off < len(b) else b""

    def acc(i: int) -> np.ndarray:
        a = gl["accessors"][i]
        dt, nc, cnt = _CT[a["componentType"]], _NC[a["type"]], a["count"]
        bv = gl["bufferViews"][a["bufferView"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        item = np.dtype(dt).itemsize * nc
        stride = bv.get("byteStride", item)
        if stride == item:
            arr = np.frombuffer(bin_, dt, cnt * nc, start).reshape(cnt, nc)
        else:
            raw = np.frombuffer(bin_, np.uint8, stride * (cnt - 1) + item, start)
            arr = np.stack([raw[k * stride: k * stride + item].view(dt) for k in range(cnt)])
        arr = arr.astype(np.float64) / _NORM[dt] if a.get("normalized") and dt in _NORM else arr.astype(np.float64 if dt == np.float32 else arr.dtype)
        return arr

    nodes = gl["nodes"]
    parent = [-1] * len(nodes)
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    rest = []
    for n in nodes:
        if "matrix" in n:                       # decompose (no shear in these files)
            m = np.array(n["matrix"], float).reshape(4, 4).T
            s = np.linalg.norm(m[:3, :3], axis=0)
            r3 = m[:3, :3] / s
            w = np.sqrt(max(1.0 + np.trace(r3), 1e-12)) / 2
            q = np.array([(r3[2, 1] - r3[1, 2]) / (4 * w), (r3[0, 2] - r3[2, 0]) / (4 * w), (r3[1, 0] - r3[0, 1]) / (4 * w), w])
            rest.append((m[:3, 3].copy(), q, s))
        else:
            rest.append((np.array(n.get("translation", [0, 0, 0]), float), np.array(n.get("rotation", [0, 0, 0, 1]), float),
                         np.array(n.get("scale", [1, 1, 1]), float)))
    order, seen = [], set()

    def visit(i):
        if i in seen:
            return
        if parent[i] >= 0:
            visit(parent[i])
        seen.add(i)
        order.append(i)
    for i in range(len(nodes)):
        visit(i)

    skins = [([int(j) for j in s["joints"]], acc(s["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1) if "inverseBindMatrices" in s
              else np.tile(np.eye(4), (len(s["joints"]), 1, 1))) for s in gl.get("skins", [])]

    tex_cache: dict[int, np.ndarray | None] = {}
    prims: list[Prim] = []
    for ni, n in enumerate(nodes):
        if "mesh" not in n:
            continue
        for pr in gl["meshes"][n["mesh"]]["primitives"]:
            if pr.get("mode", 4) != 4:
                continue
            at = pr["attributes"]
            pos = acc(at["POSITION"])[:, :3].astype(np.float64)
            nrm = acc(at["NORMAL"])[:, :3].astype(np.float64) if "NORMAL" in at else np.zeros_like(pos)
            col = np.ones((len(pos), 4))
            mat = gl["materials"][pr["material"]] if "material" in pr else {}
            pbr = mat.get("pbrMetallicRoughness", {})
            bcf = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1]), float)
            col[:, :3] *= _lin_to_srgb(bcf[:3])[None, :]          # the toy shader works on display (sRGB-like) colours
            col[:, 3] *= bcf[3]
            if "baseColorTexture" in pbr and "TEXCOORD_0" in at:
                ti = gl["textures"][pbr["baseColorTexture"]["index"]].get("source")
                if ti is not None:
                    if ti not in tex_cache:
                        tex_cache[ti] = _image_rgb(gl, bin_, ti)
                    img = tex_cache[ti]
                    if img is not None:
                        uv = acc(at["TEXCOORD_0"])[:, :2]
                        h, w = img.shape[:2]
                        x = np.clip((np.mod(uv[:, 0], 1.0) * w).astype(int), 0, w - 1)
                        y = np.clip((np.mod(uv[:, 1], 1.0) * h).astype(int), 0, h - 1)
                        col[:, :3] *= img[y, x, :3]
            if "COLOR_0" in at:
                c = acc(at["COLOR_0"])
                col[:, :c.shape[1]] *= c[:, :4]
            idx = acc(pr["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in pr else np.arange(len(pos)).reshape(-1, 3)
            jo = acc(at["JOINTS_0"]).astype(np.int64) if "JOINTS_0" in at else None
            we = acc(at["WEIGHTS_0"]).astype(np.float64) if "WEIGHTS_0" in at else None
            if we is not None:
                we = we / np.maximum(we.sum(axis=1, keepdims=True), 1e-9)
            prims.append(Prim(ni, n.get("skin"), pos, nrm, col, jo, we, idx))

    anims: dict[str, Anim] = {}
    for a in gl.get("animations", []):
        chans, dur = [], 0.0
        for ch in a["channels"]:
            tgt = ch["target"]
            if "node" not in tgt or tgt["path"] not in ("translation", "rotation", "scale"):
                continue
            smp = a["samplers"][ch["sampler"]]
            ts = acc(smp["input"])[:, 0].astype(np.float64)
            vs = acc(smp["output"]).astype(np.float64)
            interp = smp.get("interpolation", "LINEAR")
            if interp == "CUBICSPLINE":                      # keep the value of each (in-tangent, value, out-tangent) triple
                vs = vs.reshape(len(ts), 3, -1)[:, 1, :]
                interp = "LINEAR"
            chans.append(Channel(tgt["node"], tgt["path"], ts, vs, interp))
            dur = max(dur, float(ts[-1]))
        short = a.get("name", f"anim{len(anims)}").split("|")[-1]
        anims[short] = Anim(short, dur, chans)

    ch = Character(Path(path).stem, rest, parent, order, skins, prims, anims)
    offs = np.cumsum([0] + [len(p.pos) for p in prims])
    ch.idx = np.vstack([p.idx + o for p, o in zip(prims, offs[:-1])]).astype(np.uint32)
    lin = np.vstack([p.col for p in prims])
    ch.col = np.clip(lin, 0.0, 1.0).astype(np.float32)
    # normalise from the idle pose (or the rest pose)
    m0 = ch.mesh(ch.local_trs("Idle" if "Idle" in anims else None, 0.0))
    lo, hi = m0.pos.min(axis=0), m0.pos.max(axis=0)
    h = float(hi[1] - lo[1]) or 1.0
    k = 1.0 / h
    nm = np.diag([k, k, k, 1.0])
    nm[:3, 3] = [-(lo[0] + hi[0]) / 2 * k, -lo[1] * k, -(lo[2] + hi[2]) / 2 * k]
    ch.norm = nm
    return ch


__all__ = ["Character", "load"]
