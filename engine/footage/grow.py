"""``abc footage-grow``: add a little footage for one word to the pool (spec section 5). Never a bulk scrape.

* search Pexels + Pixabay (rate-limited, search JSON cached 24 h - the Pixabay rule - by ``engine/stock/clients.py``);
* keep only landscape, >= 720p, >= 4 s clips whose title/tags really name the word (``engine/stock/runtime.good_candidate``);
* download a candidate, reject dark clips, cut up to 3 non-overlapping 2.6 s windows (highest motion, no hard cut, sharp) at 1280x720 30 fps
  into ``footage/<word>/`` and register them with their licence / author / page url in ``registry.sqlite``;
* the raw download is deleted as soon as the windows are cut.
The optional CLIP check (``--clip``) is an offline-only filter (approved by the user); it is never used by ``abc make``."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from engine.compose.render import ffmpeg_exe
from engine.config import ROOT
from engine.core.consts import FOOTAGE_H, FOOTAGE_W, FOOTAGE_WINDOW_S
from engine.footage.pool import POOL_DIR, Pool, Window
from engine.lexicon import norm
from engine.stock import clients, library, runtime

MIN_H, MIN_DURATION = 720, 4.0
MAX_WINDOWS_PER_CLIP = 3
RAW_DIR = ROOT / ".work" / "footage_raw"
SAMPLE_FPS = 5.0


def motion_windows(path: Path, win_s: float = FOOTAGE_WINDOW_S, n: int = MAX_WINDOWS_PER_CLIP, max_s: float = 60.0) -> list[float]:
    """Start times of up to ``n`` non-overlapping windows: high motion, sharp, no hard cut inside."""
    cap = cv2.VideoCapture(str(path))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(int(round(vfps / SAMPLE_FPS)), 1)
    prev, motion, lap = None, [], []
    for i in range(min(total, int(max_s * vfps))):
        if not cap.grab():
            break
        if i % step:
            continue
        ok, im = cap.retrieve()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(im, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap.append(cv2.Laplacian(g, cv2.CV_32F).var())
        motion.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    cap.release()
    m = np.array(motion[1:]) if len(motion) > 1 else np.array([0.0])
    w = int(round(win_s * SAMPLE_FPS))
    if len(m) < w:
        return []
    med = float(np.median(m)) + 1e-3
    scored = []
    for s in range(0, len(m) - w + 1):
        seg = m[s:s + w]
        if seg.max() > 6 * med + 12:                                  # hard cut inside the window
            continue
        scored.append((float(seg.mean()) * (1.0 if lap[s] > 30 else 0.6), (s + 1) / SAMPLE_FPS))
    picked: list[float] = []
    for _sc, t in sorted(scored, reverse=True):
        if all(abs(t - u) >= win_s for u in picked):
            picked.append(t)
        if len(picked) == n:
            break
    return sorted(picked)


def cut_window(src: Path, start: float, out: Path, win_s: float = FOOTAGE_WINDOW_S) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{win_s:.3f}", "-i", str(src), "-vf",
                    f"scale={FOOTAGE_W}:{FOOTAGE_H}:force_original_aspect_ratio=increase,crop={FOOTAGE_W}:{FOOTAGE_H},fps=30", "-an", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-g", "30", str(out)], check=True)
    return out


def clip_check(word: str, path: Path, top_k: int = 1) -> bool:
    """CLIP check ('a photo of a {word}' must be top-``top_k`` among the lexicon words on most sampled frames). Offline only: this module
    is the only place ``abc`` loads the model (``abc make`` never does)."""
    from engine.footage.clipcheck import clip_check_video
    from engine.lexicon import load_lexicon
    ok, prob = clip_check_video(path, word, [e.word for e in load_lexicon().entries], top_k)
    print(f"    clip: {word} p={prob:.2f} -> {'ok' if ok else 'reject'}")
    return ok


def candidates(word: str, category: str = "object", per_query: int = 8) -> list[clients.Candidate]:
    out: list[clients.Candidate] = []
    for q in [word, *runtime.EXTRA_QUERY.get(word, [])]:
        for fn in (clients.pexels, clients.pixabay):
            try:
                out += fn(q, per_query)
            except Exception as e:  # noqa: BLE001 - one source failing must not stop the other
                print(f"  ! {fn.__name__} '{q}': {type(e).__name__}")
    seen, uniq = set(), []
    for c in out:
        if (c.src, c.id) not in seen:
            seen.add((c.src, c.id))
            uniq.append(c)
    return [c for c in uniq if c.width >= c.height and c.height >= MIN_H and c.duration >= MIN_DURATION and runtime.good_candidate(c, word, category)]


def safe_check(word: str, path: Path) -> tuple[bool, str]:
    from engine.footage.clipcheck import safe_check_video
    from engine.lexicon import load_lexicon
    return safe_check_video(path, word, [e.word for e in load_lexicon().entries])


def grow(word: str, max_windows: int, pool: Pool, category: str = "object", clip: bool = False, log=print, clip_top_k: int = 1,
         safe: bool = False, max_candidates: int = 12) -> int:
    """Add up to ``max_windows`` windows for ``word`` to the pool; returns how many were added."""
    wid = norm(word)
    have = {w.clip_id for w in pool.windows(wid)}
    added = 0
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for c in candidates(word, category)[:max_candidates]:
        if added >= max_windows:
            break
        cid = f"{c.src}:{c.id}"
        if cid in have:
            continue
        raw = RAW_DIR / f"{c.src}_{c.id}.mp4"
        try:
            clients.download(c, raw)
            if not library.bright_enough(raw):
                log(f"  skip {cid}: too dark")
                continue
            if clip and not clip_check(word, raw, clip_top_k):
                log(f"  skip {cid}: CLIP says it is not a {word}")
                continue
            if safe:
                ok, why = safe_check(word, raw)
                if not ok:
                    log(f"  skip {cid}: {why}")
                    continue
            starts = motion_windows(raw)
            for k, st in enumerate(starts):
                if added >= max_windows:
                    break
                dest = POOL_DIR / wid / f"{c.src}_{c.id}_{k}.mp4"
                cut_window(raw, st, dest)
                added += pool.add(Window(wid, cid, str(dest), round(st, 3), FOOTAGE_WINDOW_S, "Pexels/Pixabay licence", c.author, c.page, 0.0))
            log(f"  + {cid} by {c.author}: {len(starts)} window(s)")
        except Exception as e:  # noqa: BLE001
            log(f"  ! {cid}: {type(e).__name__}: {e}")
        finally:
            raw.unlink(missing_ok=True)
    shutil.rmtree(RAW_DIR, ignore_errors=True)
    return added


__all__ = ["candidates", "clip_check", "cut_window", "grow", "motion_windows"]
