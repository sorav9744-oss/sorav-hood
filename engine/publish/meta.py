"""Upload kit for one finished video: title, description (with chapters), tags and a 1280x720 thumbnail.

Every part is built from what this video actually shows (its letters, its words, its first-appearance times, one of
its own frames, its own caption font) and the title / thumbnail text are chosen farthest from the last ``HISTORY``
videos', so the channel page never looks like one template repeated. Nothing here is misleading: "A to Z" is only
claimed when the video covers (nearly) the whole alphabet, and only words that are sung in the video are named.
"""
from __future__ import annotations

import colorsys
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from engine.core.consts import FPS
from engine.core.hashing import stable_int

HISTORY = 500
CANDIDATES = 60
TITLE_MAX = 100              # YouTube's limit
TITLE_SOFT = 72              # longer titles are cut off in search results
FULL_ALPHABET = 24           # letters needed before a title may say "A to Z"
CHAPTER_MIN_S = 10.0         # YouTube ignores chapters shorter than this
THUMB_W, THUMB_H = 1280, 720
# words Whisper sometimes hears in a song that are not good to advertise in a title
NOT_FEATURED = {"yeah", "yippie", "laugh", "update", "unlock", "glow", "tampering", "kingfish", "night", "shh", "pop",
                "the", "and", "you", "for"}

# Titles are built ONLY from the phrases of the channel owner's three model titles:
#   "The ABC Alphabet Song | ABC Nursery Rhymes Video | Learn ABCD Song For Toddlers | A is For Apple"
#   "ABC Learning for Kids 🍎 | Master Alphabet Letters Sounds & First Words | Preschool Learning Songs 🌈"
#   "A is For Apple | Learn ABCD Video With Cartoon Egg | ABC Nursery Rhymes Video | Learning Alphabet"
# A title = 3-4 different phrases joined by " | " (first one a LEAD). The letter / word / emoji slots are filled from what this
# video really shows, and the order + choice is picked farthest from every earlier title of BOTH channels (never an exact repeat).
PHRASES: dict[str, str] = {
    "alphabet_song": "The ABC Alphabet Song",
    "nursery": "ABC Nursery Rhymes Video",
    "learn_song": "Learn ABCD Song For Toddlers",
    "is_for": "{L1} is For {W1}",
    "is_for2": "{L1} is For {W1}, {L2} is For {W2}",
    "learning_kids": "ABC Learning for Kids {E1}",
    "master": "Master Alphabet Letters Sounds & First Words",
    "preschool": "Preschool Learning Songs {E2}",
    "cartoon": "Learn ABCD Video With Cartoon {W3}",
    "learning_alpha": "Learning Alphabet",
}
LEADS = ("alphabet_song", "learning_kids", "is_for", "is_for2")
TEMPLATES = PHRASES                       # kept for callers that list the template names
FULL_ONLY: set[str] = set()
EMOJI = {"apple": "🍎", "ball": "⚽", "bus": "🚌", "car": "🚗", "cat": "🐱", "dog": "🐶", "duck": "🦆", "egg": "🥚", "elephant": "🐘",
         "fish": "🐟", "frog": "🐸", "grapes": "🍇", "guitar": "🎸", "hat": "🎩", "horse": "🐴", "ice": "🧊", "igloo": "🏠",
         "jellyfish": "🪼", "kite": "🪁", "lion": "🦁", "lemon": "🍋", "monkey": "🐒", "moon": "🌙", "nest": "🪺", "octopus": "🐙",
         "orange": "🍊", "owl": "🦉", "panda": "🐼", "pig": "🐷", "queen": "👑", "rabbit": "🐰", "rainbow": "🌈", "robot": "🤖",
         "rocket": "🚀", "sun": "☀️", "star": "⭐", "tiger": "🐯", "train": "🚂", "tree": "🌳", "umbrella": "☂️", "violin": "🎻",
         "watermelon": "🍉", "whale": "🐳", "xylophone": "🎵", "yoyo": "🪀", "zebra": "🦓", "banana": "🍌", "butterfly": "🦋",
         "carrot": "🥕", "dinosaur": "🦕", "giraffe": "🦒", "kangaroo": "🦘", "mango": "🥭", "penguin": "🐧", "strawberry": "🍓",
         "turtle": "🐢", "unicorn": "🦄", "van": "🚐", "bee": "🐝", "cake": "🎂", "drum": "🥁", "flower": "🌸", "balloon": "🎈"}
GENERIC_EMOJI = ["🌈", "⭐", "🎵", "🎈", "✨", "🎶", "🌟", "🎨"]
EXTRA_HISTORY: list[tuple[str, str, str]] = []     # titles already used on the OTHER channel (set by engine.publish.daily)

THUMB_TEXTS = ["ABC SONG", "LEARN ABC", "{L1} is for {W1}!", "{L1}{l1} {L2}{l2} {L3}{l3}", "SING ABC!", "{W1}!",
               "ABC + {W1}", "PHONICS!", "LET'S SING ABC"]

OPENINGS = [
    "Sing and dance along with the alphabet! In this song every letter comes to life with a word for its sound.",
    "A colourful ABC phonics song for toddlers and preschoolers: hear each letter, see its word, and sing along.",
    "Let's learn letters together! Each letter dances on screen with a friend whose name starts with that letter.",
    "An animated alphabet song for little learners. Watch the letters bounce to the beat and meet a word for each one.",
    "Practise letter sounds with this upbeat kids' ABC song, made for singing, dancing and pointing at the screen.",
]
CLOSINGS = [
    "Pause on any letter and ask your little one to say the word out loud!",
    "Tip for parents: sing the letter sound first, then the word, and let your child copy you.",
    "Can your child find something at home that starts with the same letter?",
    "Sing it again and try clapping on every letter!",
    "Which word was your favourite? Try making up a new word for each letter together.",
]
ABOUT = [
    "About this video:",
    "- Original animation made with our own animation software. The 3D letters, characters, colours, camera moves and "
    "the music arrangement are generated new for this video, so every video on this channel is different.",
    "{FOOTAGE}",
    "- 3D animal and kid characters: CC0 models by Quaternius, animated by us to the song.",
    "- Made for kids: an educational alphabet and phonics song for toddlers and preschoolers (ages 1-5). Watch together!",
    "- Music: our own ABC song with a backing track arranged fresh for this video.",
]
BASE_TAGS = ["abc song", "alphabet song", "phonics song", "abc for kids", "learn abc", "kids songs", "toddler learning",
             "preschool learning", "letter sounds", "abc phonics", "alphabet for toddlers", "kindergarten songs",
             "learn letters", "abcd song", "nursery songs", "educational video for kids", "sing along"]
HASHTAGS = ["#abcsong", "#phonics", "#kidssongs", "#alphabet", "#learnabc", "#toddlerlearning", "#preschool"]


@dataclass
class UploadKit:
    title: str
    description: str
    tags: list[str]
    thumbnail: Path
    template: str
    thumb_text: str


def _words(slots) -> list[tuple[str, str, float]]:
    """(LETTER, word, first time in s) per letter, in song order."""
    out, seen = [], set()
    for s in slots:
        L, w = s.lyric.letter.upper(), s.lyric.word
        if L not in seen:
            seen.add(L)
            out.append((L, w, s.t0))
    return out


def _featurable(w: str) -> bool:
    return w.isalpha() and 3 <= len(w) <= 10 and w.lower() not in NOT_FEATURED


def _fill(tpl: str, feat: list[tuple[str, str, float]]) -> str:
    d = {}
    for i, (L, w, _) in enumerate(feat, 1):
        d[f"L{i}"], d[f"l{i}"], d[f"W{i}"] = L, L.lower(), " ".join(x.capitalize() for x in w.split())
        d[f"E{i}"] = EMOJI.get(w.lower().split()[-1]) or GENERIC_EMOJI[stable_int(f"emoji/{w}/{i}", 31) % len(GENERIC_EMOJI)]
    for i in (1, 2, 3):
        d.setdefault(f"E{i}", GENERIC_EMOJI[i])
    return tpl.format(**d)


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))


def _similarity(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / max(1, len(ta | tb))


def _compose(rng, feat) -> tuple[str, str]:
    lead = LEADS[int(rng.integers(0, len(LEADS)))]
    rest = [k for k in PHRASES if k != lead and not (k.startswith("is_for") and lead.startswith("is_for"))]
    n = int(rng.integers(2, 4))
    keys = [lead] + [rest[i] for i in rng.choice(len(rest), size=n, replace=False)]
    if sum(k.startswith("is_for") for k in keys) > 1:
        keys = [k for i, k in enumerate(keys) if i == 0 or not k.startswith("is_for")]
    title = " | ".join(_fill(PHRASES[k], feat) for k in keys)
    title = re.sub(r"\s+\|", " |", re.sub(r" {2,}", " ", title)).strip()
    return title, "+".join(keys)


def _pick_title(rng, words, history) -> tuple[str, str, list]:
    feat_pool = [x for x in words if _featurable(x[1])] or words or [("A", "apple", 0.0)]
    history = list(history) + list(EXTRA_HISTORY)
    used = {h[0].lower() for h in history}
    recent_tpl = [h[1] for h in history[:6]]
    best, best_score = None, -1e9
    for _ in range(CANDIDATES * 3):
        idx = sorted(rng.choice(len(feat_pool), size=min(3, len(feat_pool)), replace=False))
        feat = [feat_pool[i] for i in idx]
        while len(feat) < 3:
            feat.append(feat[-1])
        title, k = _compose(rng, feat)
        if len(title) > TITLE_MAX or title.lower() in used:
            continue
        sim = max((_similarity(title, h[0]) for h in history[:HISTORY]), default=0.0)
        score = (1.0 - sim) - (0.4 if k in recent_tpl else 0.0) - (0.15 if len(title) > 90 else 0.0)
        if score > best_score:
            best, best_score = (title, k, feat), score
    if best is None:                              # every candidate was taken (never in practice): add the run's letters
        title, k = _compose(rng, feat)
        best = (f"{title[:80]} | {''.join(L for L, _, _ in feat_pool[:5])}", k, feat)
    return best


def _chapters(words, duration: float) -> list[str]:
    marks = [(0.0, "Let's sing!")]
    for L, w, t in words:
        if t - marks[-1][0] >= CHAPTER_MIN_S and duration - t >= CHAPTER_MIN_S:
            marks.append((t, f"{L} for {w}"))
    if len(marks) < 3:
        return []
    return [f"{int(t // 60)}:{int(t % 60):02d} {name}" for t, name in marks]


FOOTAGE_NONE = "- No re-uploaded, compiled or third-party footage is used."
FOOTAGE_SOME = ("- A few short real-world clips (free licence, Pexels / Pixabay) show what some words look like; everything else, "
                "including all letters and characters, is our own animation.")


def _description(rng, words, duration, feat, stock_blocks: int = 0) -> str:
    pairs = ", ".join(f"{L} for {w}" for L, w, _ in words)
    parts = [OPENINGS[int(rng.integers(0, len(OPENINGS)))], "", f"In this video: {pairs}."]
    ch = _chapters(words, duration)
    if ch:
        parts += ["", *ch]
    tags = list(rng.choice(HASHTAGS, size=3, replace=False))
    parts += ["", CLOSINGS[int(rng.integers(0, len(CLOSINGS)))], "", *[x.replace("{FOOTAGE}", FOOTAGE_SOME if stock_blocks else FOOTAGE_NONE) for x in ABOUT], "", " ".join(tags)]
    return "\n".join(parts)


def _tags(rng, feat, words) -> list[str]:
    tags = list(rng.choice(BASE_TAGS, size=10, replace=False))
    tags += [f"{w.lower()} song" for _, w, _ in feat[:2]] + [f"letter {L.lower()}" for L, _, _ in feat]
    out, total = [], 0
    for t in dict.fromkeys(tags):
        if total + len(t) + 1 > 480:            # YouTube allows 500 characters of tags
            break
        out.append(t)
        total += len(t) + 1
    return out


def _vivid(rng) -> tuple[float, float, float]:
    return colorsys.hsv_to_rgb(float(rng.random()), float(rng.uniform(0.75, 0.95)), float(rng.uniform(0.85, 1.0)))


def _frame(video: Path, t: float, out: Path) -> Image.Image:
    from engine.compose.render import ffmpeg_exe
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                    "-vf", f"scale={THUMB_W}:{THUMB_H}", str(out)], check=True)
    return Image.open(out).convert("RGB")


def _thumbnail(rng, video: Path, slots, plans, feat, history, out: Path, duration: float) -> str:
    from engine.geom.text import font_paths
    from engine.render.textquad import text_image
    recent = {h[2] for h in history[:len(THUMB_TEXTS) // 2]}
    options = [t for t in THUMB_TEXTS if t not in recent] or THUMB_TEXTS
    raw = options[int(rng.integers(0, len(options)))]
    text = _fill(raw, feat)
    if len(text) > 18:
        text = "ABC SONG"
    word = feat[0][1]
    slot = next((s for s in slots if s.lyric.word == word), slots[len(slots) // 2])
    t = min((slot.f0 + slot.f1) / 2 / FPS, max(0.0, duration - 1.0))
    img = _frame(video, t, out.with_suffix(".frame.png"))
    out.with_suffix(".frame.png").unlink(missing_ok=True)
    plan = next((p for p in plans if p.word == word), plans[0] if plans else None)
    fonts = {p.stem: p for p in font_paths()}
    font = fonts.get(plan.caption.font) if plan is not None else None
    font = font or next(iter(fonts.values()))
    c1, c2 = _vivid(rng), _vivid(rng)
    parts = text.split(" ", 1)
    px = int(THUMB_H * rng.uniform(0.16, 0.21))
    tx = text_image([(parts[0], c1)] + ([(parts[1], c2)] if len(parts) > 1 else []), px, font, stroke=max(6, px // 10))
    if tx.width > THUMB_W * 0.92:
        k = THUMB_W * 0.92 / tx.width
        tx = tx.resize((int(tx.width * k), int(tx.height * k)), Image.LANCZOS)
    shadow = Image.new("RGBA", tx.size, (0, 0, 0, 0))
    shadow.putalpha(tx.getchannel("A").point(lambda a: int(a * 0.55)).filter(ImageFilter.GaussianBlur(px // 12)))
    # always in the top band: the video's own caption sits near the bottom of every frame
    x = int((THUMB_W - tx.width) * rng.choice([0.04, 0.5, 0.96]))
    y = int(THUMB_H * rng.uniform(0.02, 0.06))
    base = img.convert("RGBA")
    base.alpha_composite(shadow, (x + px // 20, y + px // 16))
    base.alpha_composite(tx, (x, y))
    base.convert("RGB").save(out, "JPEG", quality=90)
    return raw


def build(video: Path, seed: int, slots, plans, duration: float, store, stock_blocks: int = 0) -> UploadKit:
    """Write ``<video>.txt`` (title / description / tags, ready to paste) and ``<video>.jpg`` next to the video."""
    rng = np.random.default_rng(stable_int(f"publish/{seed}", 31))
    history = store.published(HISTORY) if store is not None else []
    words = _words(slots)
    title, tpl, feat = _pick_title(rng, words, history)
    desc = _description(rng, words, duration, feat, stock_blocks)
    tags = _tags(rng, feat, words)
    thumb = video.with_suffix(".jpg")
    thumb_text = _thumbnail(rng, video, slots, plans, feat, history, thumb, duration)
    kit = UploadKit(title, desc, tags, thumb, tpl, thumb_text)
    video.with_suffix(".txt").write_text(
        f"TITLE\n{title}\n\nDESCRIPTION\n{desc}\n\nTAGS\n{', '.join(tags)}\n\nTHUMBNAIL\n{thumb.name}\n\n"
        "SETTINGS\nAudience: Yes, it's made for kids\n", encoding="utf-8")
    if store is not None:
        store.add_publish(video.name, title, tpl, thumb_text)
    return kit
