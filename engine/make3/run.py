"""``abc make`` (v3): one song from ``music/`` -> ONE finished video, generated fresh at render time (spec pipeline + M7).

    pick music (least recently used) -> analyse (beats, sections, words) -> match sung words to the lexicon -> plan the whole video from the
    seed (genomes, schedule, footage ladder) -> NOVELTY GATE on a 12-frame preview (re-plan when too close to an earlier video) -> render
    live through ffmpeg with the song's audio -> QA gates -> commit to the registry -> clean up the work folder.

Seed: ``os.urandom`` unless ``--seed``; written into the MP4 comment and the variation report. No ML model is ever loaded here (the CLIP
checks are offline tools). Exactly one MP4 is written per run; the temporary files live in ``.work/<run_id>/`` and are deleted on success."""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import psutil

import catalog.grammars
from engine.compose.render import pick_encoder
from engine.config import ROOT, cfg
from engine.core.consts import FPS, NOVELTY_HISTORY
from engine.core.hashing import stable_int
from engine.core.variation import ParamLog
from engine.creative.motion import MOTION_SPEC
from engine.creative.schedule import hit_beat_errors
from engine.creative.show import Show
from engine.creative.stage import STAGE_SPEC
from engine.footage.ladder import RUNG_NAMES
from engine.footage.pool import Pool
from engine.make3 import qa
from engine.music.analysis import MusicError, analyze_music, file_sha
from engine.render.encode import FrameSink
from engine.render.gl import GL, make_context
from engine.render.toy import ToyRenderer
from engine.unique import genome as G
from engine.unique import novelty as N
from engine.unique.store import GenomeStore

MUSIC_DIR = ROOT / "music"
AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}
MAX_REPLAN = 4
PREVIEW_SIZE = (480, 270)
PREVIEW_FRAMES = N.NOVELTY_FRAMES


@dataclass
class MakeResult:
    ok: bool
    path: str = ""
    seed: int = 0
    attempt: int = 0
    run_id: str = ""
    music: str = ""
    frames: int = 0
    seconds_video: float = 0.0
    plan_s: float = 0.0
    preview_s: float = 0.0
    render_s: float = 0.0
    total_s: float = 0.0
    fps_render: float = 0.0
    peak_rss_mb: float = 0.0
    rungs: dict = field(default_factory=dict)
    macro_share: float = 0.0
    title: str = ""
    kit: dict = field(default_factory=dict)
    stock_blocks: int = 0
    replans: list = field(default_factory=list)
    qa: dict = field(default_factory=dict)
    params: int = 0
    report: str = ""
    notes: list = field(default_factory=list)
    arrangement: dict = field(default_factory=dict)
    arrange_s: float = 0.0


def pick_music(store: GenomeStore, explicit: str | None = None) -> Path:
    """The least recently used file of ``music/`` (never-used first). The engine never generates music: no file -> MusicError."""
    if explicit:
        p = Path(explicit)
        p = p if p.is_absolute() else (ROOT / p if (ROOT / p).exists() else MUSIC_DIR / p)
        if not p.exists():
            raise MusicError(f"music file not found: {explicit}")
        return p
    files = sorted(f for f in MUSIC_DIR.glob("*") if f.suffix.lower() in AUDIO_SUFFIXES)
    if not files:
        raise MusicError(f"no music in {MUSIC_DIR} - add a song (the engine never invents music)")
    return min(files, key=lambda f: (store.music_last_used(file_sha(f)), f.name))


def _peak_rss_mb() -> float:
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)


def _seed_for(seed: int, attempt: int) -> int:
    return seed if attempt == 0 else (seed + stable_int(f"replan{attempt}", 31)) % (2**31)


def _video_frames(video: Path, k: int = PREVIEW_FRAMES) -> list[np.ndarray]:
    import cv2
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in range(k):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * n / k))
        ok, im = cap.read()
        if ok:
            out.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def _fingerprint(show: Show, frames: list[np.ndarray], plans: list) -> N.VideoFingerprint:
    stage_vec = G.encode(STAGE_SPEC, show.stage_genome(0))
    ids = [N.genome_id(p.word, p.obj_g) for p in plans]
    mvs = [G.encode(MOTION_SPEC, p.motion_g[w]) for p in plans for w in ("up", "lo", "obj")]
    return N.make_fingerprint(frames, stage_vec, ids, mvs)


def make(seed: int | None = None, music: str | None = None, draft: bool = False, limit_s: float | None = None, out_dir: Path | None = None,
         keep_work: bool = False, replace_out: bool = False, store: GenomeStore | None = None, log=print, width: int | None = None,
         height: int | None = None, msaa: int = 4, skip_gate: bool = False, report_dir: Path | None = None,
         original_audio: bool = False) -> MakeResult:
    t_all = time.time()
    catalog.grammars.load_all()
    store = store or GenomeStore()
    pool = Pool(store) if cfg().get("stock_footage", True) else None     # off: every block is the 3D macro shot
    seed = int.from_bytes(os.urandom(8), "little") >> 33 if seed is None else int(seed)
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"_{seed}"
    work = ROOT / ".work" / run_id
    work.mkdir(parents=True, exist_ok=True)
    out_dir = Path(out_dir) if out_dir else ROOT / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = (width, height) if width and height else ((960, 540) if draft else (1920, 1080))
    res = MakeResult(False, seed=seed, run_id=run_id)

    song = pick_music(store, music)
    res.music = song.name
    log(f"[make] run {run_id}  song {song.name}  {W}x{H}")
    mm = analyze_music(song, log=log)
    # ── audio: the song's own vocal over a backing track no earlier video of this song used ──────────────
    arr = None
    audio_src = song
    if not original_audio:
        from engine.music import rearrange as RA
        arr = RA.rearrange(song, seed, store, work, log=log)
        res.arrange_s = arr.seconds
        if arr.ok:
            RA.resync_music_map(mm, arr)
            audio_src = arr.wav
            res.arrangement = {"seed": arr.seed, "novelty": round(arr.novelty, 3), **arr.descriptor,
                               "qa": {k: v for k, v in arr.qa.items() if k not in ("pass",)}}
        else:
            res.notes.append(f"re-arrangement: {len(arr.tries)} plans failed the audio gates "
                             f"({[t['failed'] for t in arr.tries]}); the original song audio was used")
    known = [N.VideoFingerprint.from_json(s) for s in store.videos(NOVELTY_HISTORY)]

    # ── plan + novelty gate on a cheap preview ──────────────────────────────
    pctx = make_context()
    pga = GL(*PREVIEW_SIZE, 2, ctx=pctx)
    pgb = GL(*PREVIEW_SIZE, 2, ctx=pctx)
    ptr = ToyRenderer(pga)
    show: Show | None = None
    plan_s = prev_s = 0.0
    for attempt in range(MAX_REPLAN + 1):
        s_att = _seed_for(seed, attempt)
        t1 = time.time()
        show = Show(mm, s_att, log=ParamLog(), store=store, pool=pool, video_id=run_id)
        plans = show.plan_all()
        plan_s += time.time() - t1
        if skip_gate:
            res.attempt = attempt
            break
        t2 = time.time()
        fp = _fingerprint(show, show.preview(ptr, pga, pgb, PREVIEW_FRAMES), plans)
        prev_s += time.time() - t2
        why = N.too_close(fp, known, STAGE_SPEC)
        if why is None or attempt == MAX_REPLAN:
            res.attempt = attempt
            if why is not None:
                res.notes.append(f"novelty gate: still too close after {MAX_REPLAN} re-plans ({why}); kept the last plan")
            break
        res.replans.append(why)
        log(f"[make] novelty gate: {why} -> re-plan {attempt + 1}")
    del pga, pgb, ptr
    res.plan_s, res.preview_s = round(plan_s, 2), round(prev_s, 2)
    assert show is not None
    f_to = show.total_frames if limit_s is None else min(show.total_frames, int(limit_s * FPS))
    res.frames, res.seconds_video = f_to, round(f_to / FPS, 2)
    log("\n".join(show.footage_report()[-2:]))

    # ── render ──────────────────────────────────────────────────────────────
    ga = GL(W, H, msaa)
    gb = GL(W, H, msaa, ctx=ga.ctx)
    tr = ToyRenderer(ga)
    tmp_video = work / "video.mp4"
    arr_note = (f" arrangement={arr.descriptor.get('groove')}/{arr.descriptor.get('comp')}/{arr.descriptor.get('bass')}"
                if arr is not None and arr.ok else " arrangement=original")
    comment = f"abc-engine v3 seed={seed} attempt={res.attempt} music={song.name}{arr_note} run={run_id}. {show.credits()}"[:3500]
    sink = FrameSink(tmp_video, W, H, FPS, pick_encoder(), audio=audio_src, audio_ss=0.0, audio_t=f_to / FPS, comment=comment)
    t_r = time.time()
    peak = 0.0
    seg_marks = {sg.f0: sg for sg in show.segments}
    for f, buf in show.frames(tr, ga, gb, 0, f_to):
        sink.write(buf)
        if f in seg_marks:
            peak = max(peak, _peak_rss_mb())
            sg = seg_marks[f]
            if sg.kind == "block" and sg.slot.k % 8 == 0:
                log(f"[make] block {sg.slot.k:2d} {sg.slot.lyric.letter} {sg.slot.lyric.word:10s} {100 * f / max(f_to, 1):3.0f}%  {_peak_rss_mb():.0f} MB")
    sink.close()
    res.render_s = round(time.time() - t_r, 1)
    res.fps_render = round(f_to / max(res.render_s, 1e-6), 1)
    res.peak_rss_mb = max(peak, _peak_rss_mb())

    # ── QA gates ────────────────────────────────────────────────────────────
    errs = [max(hit_beat_errors(s, mm.beatmap).values()) for s in show.slots if s.f1 <= f_to]
    res.qa = qa.check(tmp_video, f_to, errs, res.peak_rss_mb)
    res.rungs = {r: sum(c.rung == r for c in show.footage.values()) for r in RUNG_NAMES}
    res.macro_share = round(show.macro_share, 3)
    res.stock_blocks = sum(c.window is not None for c in show.footage.values())
    res.params = len(show.log)
    log(f"[make] QA {'PASS' if res.qa['ok'] else 'FAIL'}: " + ", ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in res.qa["checks"].items()))
    if not res.qa["ok"]:
        res.notes.append(f"QA failed; work folder kept: {work}")
        res.total_s = round(time.time() - t_all, 1)
        return res

    # ── commit + deliver + clean up ─────────────────────────────────────────
    name = f"ABC_{time.strftime('%Y%m%d-%H%M')}_{seed}.mp4"
    final = out_dir / name
    if replace_out:
        for old in sorted(out_dir.glob("*.mp4")):
            for side in (old, old.with_suffix(".txt"), old.with_suffix(".jpg")):      # the video and its upload kit
                side.unlink(missing_ok=True)
    shutil.move(str(tmp_video), str(final))
    real_fp = N.make_fingerprint(_video_frames(final), G.encode(STAGE_SPEC, show.stage_genome(0)), [N.genome_id(p.word, p.obj_g) for p in show.used_plans()],
                                 [G.encode(MOTION_SPEC, p.motion_g[w]) for p in show.used_plans() for w in ("up", "lo", "obj")])
    store.add_video(name, real_fp.to_json())
    show.commit_genomes(show.used_plans())
    show.commit()
    store.mark_music(file_sha(song), str(song))
    if arr is not None and arr.ok:
        RA.commit(store, name, arr)
        for k, v in (arr.log.values.items() if arr.log else []):
            show.log.record(f"audio/{k}", v)
        show.log.entity("audio/arrangement", json.dumps(arr.descriptor, sort_keys=True))
    rep_dir = Path(report_dir) if report_dir else ROOT / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    show.log.entity("video/seed", str(seed))
    show.log.save(rep_dir / f"{final.stem}_variation_report.json")
    res.report = str(rep_dir / f"{final.stem}_variation_report.json")
    res.path, res.ok = str(final), True
    try:                                       # upload kit next to the video: <name>.txt (title/description/tags) + <name>.jpg
        from engine.publish.meta import build as build_upload_kit
        kit = build_upload_kit(final, seed, [s for s in show.slots if s.f1 <= f_to], show.used_plans(), f_to / FPS, store, stock_blocks=res.stock_blocks)
        res.title = kit.title
        res.kit = {"title": kit.title, "description": kit.description, "tags": kit.tags, "thumbnail": str(kit.thumbnail),
                   "template": kit.template}
        log(f"[make] title: {kit.title}")
    except Exception as e:                     # never lose a finished video over its metadata
        res.notes.append(f"upload kit failed: {e!r}")
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    res.total_s = round(time.time() - t_all, 1)
    summary = {**{k: v for k, v in asdict(res).items() if k not in ("qa",)}, "path": str(final), "qa_checks": res.qa["checks"], "footage": show.footage_report()}
    (rep_dir / f"{final.stem}_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    log(f"[make] done: {final.name}  {res.seconds_video:.0f}s video in {res.total_s:.0f}s  ({res.fps_render} fps render)  peak {res.peak_rss_mb:.0f} MB  {res.params} params")
    return res


__all__ = ["MakeResult", "make", "pick_music"]
