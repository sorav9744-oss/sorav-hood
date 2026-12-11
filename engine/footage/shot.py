"""A footage shot: one pooled window played with a variant applied (mirror, crop + pan, speed, colour grade), frame by frame.

``frame(i)`` returns an RGB uint8 (H, W, 3) array for output frame ``i`` of the shot. Reading is sequential when frames are asked in
order (the renderer does) and seeks otherwise, so ``frame`` is a pure function of ``i`` for a given window + variant."""
from __future__ import annotations

import cv2
import numpy as np

from engine.core.consts import EPS, FPS
from engine.footage.pool import Window
from engine.footage.variant import Realised

SKIP_MAX = 8                       # decode-forward limit before a seek is cheaper


class FootageShot:
    def __init__(self, window: Window, params: Realised, width: int, height: int, n_frames: int, fps: int = FPS):
        self.w, self.p, self.W, self.H, self.n, self.fps = window, params, width, height, max(n_frames, 1), fps
        self.cap = cv2.VideoCapture(window.path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open footage {window.path}")
        self.src_fps = self.cap.get(cv2.CAP_PROP_FPS) or float(fps)
        self.src_n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._pos = -1                      # index of the last frame read from the file
        self._last: np.ndarray | None = None

    def _source_index(self, i: int) -> int:
        t = (i / self.fps) * self.p.speed                              # seconds into the window
        t = t % max(self.w.length, EPS)                                # a window shorter than the shot loops
        return min(int(round((self.w.offset + t) * self.src_fps)), max(self.src_n - 1, 0))

    def _read(self, idx: int) -> np.ndarray:
        if idx == self._pos and self._last is not None:
            return self._last
        if 0 <= self._pos < idx <= self._pos + SKIP_MAX:                # a few frames ahead (speed > 1): decode forward instead of seeking
            while self._pos < idx - 1 and self.cap.grab():
                self._pos += 1
        elif idx != self._pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, im = self.cap.read()
        if not ok:
            if self._last is None:
                raise RuntimeError(f"cannot read frame {idx} of {self.w.path}")
            return self._last
        self._pos, self._last = idx, im
        return im

    def frame(self, i: int) -> np.ndarray:
        im = self._read(self._source_index(i))
        h, w = im.shape[:2]
        p = self.p
        if p.mirror:
            im = im[:, ::-1]
        z = max(p.zoom, 1.0)
        cw, ch = w / z, h / z
        u = 2.0 * min(i / self.n, 1.0) - 1.0                           # -1 .. 1 over the shot: the pan travels across the crop margin
        x0 = (w - cw) / 2 + p.pan[0] * (w - cw) / 2 * u
        y0 = (h - ch) / 2 + p.pan[1] * (h - ch) / 2 * u
        x0, y0 = float(np.clip(x0, 0, w - cw)), float(np.clip(y0, 0, h - ch))
        mat = np.array([[self.W / cw, 0, -x0 * self.W / cw], [0, self.H / ch, -y0 * self.H / ch]], np.float32)
        out = cv2.warpAffine(np.ascontiguousarray(im), mat, (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if abs(p.hue) > 0.05 or abs(p.sat - 1.0) > 0.005 or abs(p.gain - 1.0) > 0.005:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)                 # grade with look-up tables on the 8-bit channels (float HSV was 5x slower)
            ar = np.arange(256, dtype=np.float32)
            lut_h = ((ar + p.hue / 2.0) % 180.0).astype(np.uint8)
            lut_s = np.clip(ar * p.sat, 0, 255).astype(np.uint8)
            lut_v = np.clip(ar * p.gain, 0, 255).astype(np.uint8)
            out = cv2.cvtColor(cv2.merge([cv2.LUT(hsv[..., 0], lut_h), cv2.LUT(hsv[..., 1], lut_s), cv2.LUT(hsv[..., 2], lut_v)]), cv2.COLOR_HSV2BGR)
        return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        self.cap.release()
