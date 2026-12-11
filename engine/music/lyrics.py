"""Lyric blocks (spec v3 pipeline step 2): the sung "X is for Y, sound sound" lines found in the whisper word timings and matched to
the lexicon (rapidfuzz). Unknown sung words become ``generic_toy`` entries instead of failing. When a song has no usable lyrics,
``grid_blocks`` lays the 26 letters on the bar grid (spec 14.1 fallback 2) and lets the planner choose the words."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np

from engine.lexicon import LETTERS, Entry, Lexicon, norm
from engine.music.beatmap import BeatMap
from engine.timeline.analyze import LETTER_NAMES

IS_WORDS = {"as", "his", "it", "is"}
FOR_WORDS = {"for", "four", "4", "fore", "or"}
MIN_BLOCK_CONF = 0.55
GRID_BARS = 4                     # lyric-free fallback: bars per letter block
SFX_TOKENS = 3                    # words sung after the object word that belong to the block ("Crunch Crunch")


@dataclass
class LyricBlock:
    letter: str
    entry: Entry
    pass_index: int
    t_letter: float                # onset of the sung letter name
    t_is: float                    # onset of "is"
    t_word: float                  # onset of the object word
    t_word_end: float
    t_sfx: float | None            # onset of the sound words after it, if any
    t_end: float                   # next block's letter onset (or an estimate for the last one)
    confidence: float
    sung_word: str = ""
    options: tuple[str, ...] = ()   # candidate letters of an unknown name (sung letter, word initial)
    sung_letter: str = ""           # the letter the singer named ("F is for phone" -> F)

    @property
    def word(self) -> str:
        return self.entry.word


def _is_word(n: str) -> bool:
    from rapidfuzz import fuzz
    return n in IS_WORDS or fuzz.ratio(n, "is") >= 60


LETTER_S = re.compile(r"[A-Za-z]['’]s[.,!?]?")      # "N's for nut"
# mis-heard lyrics seen in the songs: never shown on screen or put in a title; the letter gets a real word instead
JUNK_WORDS = {"l", "yo", "ivus", "yooka", "mini", "over", "vol", "bending", "belle", "nectar", "ink and", "cool to check it's", "seabird", "blocks"}
FILLER = {"to", "it's", "its", "and", "the", "a", "of", "is", "it", "check", "i", "you", "we", "on", "in", "with", "for", "this", "that"}


def _junk(phrase: str) -> bool:
    """A mis-heard phrase rather than a thing a child can see: a known junk name, an apostrophe, too short, or mostly filler words."""
    p = phrase.strip().lower()
    toks = [t for t in re.split(r"[\s-]+", p) if t]
    return (p in JUNK_WORDS or norm(p) in {norm(j) for j in JUNK_WORDS} or "'" in p or "’" in p or len(norm(p)) < 3
            or (len(toks) >= 2 and sum(t in FILLER for t in toks) * 2 >= len(toks)))


MAX_PHRASE = 5                    # longest object name in tokens ("x marks the spot", "ice cream truck")


def _phrase_tokens(words: list[dict], j0: int) -> list[int]:
    """Token indices of the object name that starts at ``j0``: lowercase continuation words, stopping at the sound words that follow it
    (Whisper capitalises them: "yellow bus Bip, bip"), at a repeated pair ("crunch crunch"), at punctuation, and at hyphen noise."""
    idx = [j0]
    j = j0 + 1
    while j < len(words) and len(idx) < MAX_PHRASE:
        t, prev = words[j]["text"], words[j - 1]["text"]
        if prev.endswith((",", ".", "!", "?")) or not (t[:1].islower() or t[:1] == "-"):
            break
        if t[:1] == "-" and len(norm(prev)) > 1:                 # "x -ray" is a name, "queen -o -wap" is noise
            break
        if j + 1 < len(words) and norm(t) == norm(words[j + 1]["text"]):
            break
        idx.append(j)
        j += 1
    return idx


def find_lyric_blocks(words: list[dict], lex: Lexicon) -> list[LyricBlock]:
    """``words`` = whisper tokens ``[{text, s, e, p}]``. Returns blocks in song order; ``t_end`` chains each block to the next."""
    toks = [norm(w["text"]) for w in words]
    out: list[LyricBlock] = []
    i = 0
    while i < len(words) - 2:
        if i + 2 < len(words) and _is_word(toks[i + 1]) and toks[i + 2] in FOR_WORDS:                # "N is for nut"
            j0, i_is, sung_letter = i + 3, i + 1, LETTER_NAMES.get(toks[i])
        elif LETTER_S.fullmatch(words[i]["text"].strip()) and toks[i + 1] in FOR_WORDS:             # "N's for nut"
            j0, i_is, sung_letter = i + 2, i, words[i]["text"].strip()[0].upper()
        else:
            i += 1
            continue
        if j0 >= len(words):
            break
        span = _phrase_tokens(words, j0)
        n = len(span)                                          # an object name is the whole lowercase run before the sound words ("ice cream truck")
        spoken = " ".join(words[j]["text"] for j in span).replace(" -", "-")
        ent, conf = lex.match(spoken, sung_letter)
        if sung_letter and ent.letter != sung_letter:
            conf *= 0.92                                       # sung letter disagrees with the word's letter: allowed, penalised
        best = (ent, conf, n)
        ent, conf, n = best
        options: tuple[str, ...] = ()
        if not ent.known:                                      # unknown phrase: keep it whole; its letter is settled below, in alphabet order
            n = len(span)
            phrase = " ".join(words[j]["text"].strip().lower().strip(",.!?\"[]") for j in span).replace(" -", "-")
            first = next((c for c in phrase if c.isalpha()), "").upper()
            options = tuple(dict.fromkeys(c for c in (sung_letter, first) if c and c in LETTERS))
            if not options:
                i += 1
                continue
            ent, conf = Lexicon.fallback(phrase, options[0]), MIN_BLOCK_CONF
        if conf < MIN_BLOCK_CONF:
            i += 1
            continue
        i_end = span[n - 1]
        sfx = [words[j] for j in range(i_end + 1, min(i_end + 1 + SFX_TOKENS, len(words)))
               if not (norm(words[j]["text"]) in LETTER_NAMES and len(norm(words[j]["text"])) == 1)]
        out.append(LyricBlock(letter=ent.letter, entry=ent, pass_index=0, t_letter=float(words[i]["s"]), t_is=float(words[i_is]["s"]),
                              t_word=float(words[j0]["s"]), t_word_end=float(words[i_end]["e"]),
                              t_sfx=float(sfx[0]["s"]) if sfx else None, t_end=float(words[i_end]["e"]), confidence=float(conf),
                              sung_word=" ".join(words[j]["text"] for j in span[:n]), options=options,
                              sung_letter=sung_letter or ""))
        i = i_end + 1
    prev_idx = -1                                              # unknown names: the sung letter and the word's initial compete; the next letter of the alphabet wins
    for b in out:
        if b.options:
            idxs = [LETTERS.index(c) for c in b.options]
            fit = [k for k in idxs if k == prev_idx + 1] or sorted(k for k in idxs if prev_idx < k <= prev_idx + 3)
            k = fit[0] if fit else idxs[0]
            if LETTERS[k] != b.entry.letter:
                b.entry = replace(b.entry, letter=LETTERS[k])
            b.letter = LETTERS[k]
        elif b.sung_letter in LETTERS and b.sung_letter != b.letter and LETTERS.index(b.sung_letter) == prev_idx + 1:
            b.letter = b.sung_letter                           # "F is for phone": the screen follows the sung alphabet, not the spelling
            if norm(b.entry.word).startswith(b.letter.lower()):
                b.entry = replace(b.entry, letter=b.letter)
        prev_idx = LETTERS.index(b.letter)
        if (not b.entry.known and _junk(b.entry.word)) or not norm(b.entry.word).startswith(b.letter.lower()):
            real = sorted((e for e in lex.for_letter(b.letter) if norm(e.word).startswith(b.letter.lower())),
                          key=lambda e: (len(e.word), e.word))       # mis-heard or mis-spelled ("phone" under F): a real word of that letter
            if real:
                b.entry = real[0]
    # passes: a new pass starts whenever the letter index stops increasing; repeated letters keep the more confident line
    clean: list[LyricBlock] = []
    pass_i = 0
    for b in out:
        if clean:
            prev = clean[-1]
            li, pi = LETTERS.index(b.letter), LETTERS.index(prev.letter)
            if li == pi:
                if b.confidence > prev.confidence:
                    b.pass_index = prev.pass_index
                    clean[-1] = b
                continue
            if li < pi:
                pass_i += 1
        b.pass_index = pass_i
        clean.append(b)
    typical = float(np.median(np.diff([b.t_letter for b in clean]))) if len(clean) > 1 else 4.0
    for k, b in enumerate(clean):
        nxt = clean[k + 1] if k + 1 < len(clean) else None
        b.t_end = nxt.t_letter if nxt and nxt.pass_index == b.pass_index else b.t_letter + typical
    return clean


def grid_blocks(bm: BeatMap, lex: Lexicon, rng: np.random.Generator, letters: str = LETTERS) -> list[LyricBlock]:
    """Lyric-free songs: one block per letter on a ``GRID_BARS``-bar grid from the first downbeat; words drawn from the lexicon."""
    out: list[LyricBlock] = []
    t0 = float(bm.bar_starts[0])
    for k, L in enumerate(letters):
        s, e = bm.bar_time(k * GRID_BARS), bm.bar_time((k + 1) * GRID_BARS)
        if e > bm.duration:
            break
        cands = lex.for_letter(L) or [Lexicon.fallback(L.lower(), L)]
        ent = cands[int(rng.integers(0, len(cands)))]
        beat = (e - s) / (GRID_BARS * bm.beats_per_bar)
        out.append(LyricBlock(letter=L, entry=ent, pass_index=0, t_letter=s, t_is=s + beat * 1.5, t_word=s + beat * 3.0, t_word_end=s + beat * 4.5,
                              t_sfx=s + beat * 5.5, t_end=e, confidence=0.0))
    return out if t0 >= 0 else out
