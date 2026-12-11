"""CLIP zero-shot checks - OFFLINE ONLY (approved by the user for exactly two uses):

  1. ``abc footage-grow --clip``: a candidate clip must really show the word ("a photo of a {word}" is top-1 among the catalog words);
  2. ``tools/clip_spotcheck.py``: does a model recognise our generated objects?

``abc make`` never imports this module (a test enforces it). Model: ``openai/clip-vit-base-patch32`` (MIT licence) through
``transformers``; the weights are cached in ``.cache/models/clip`` (not in the shared Hugging Face cache) and run on the CPU."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.config import ROOT

OFFLINE_ONLY = True
MODEL_ID = "openai/clip-vit-base-patch32"
CACHE = ROOT / ".cache" / "models" / "clip"
PROMPTS = {"photo": "a photo of a {}", "toy": "a 3D toy rendering of a {}"}

_MODEL: dict = {}


def _load():
    if not _MODEL:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        CACHE.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(max(1, torch.get_num_threads() // 2))        # leave half the CPU to everything else on this laptop
        _MODEL["m"] = CLIPModel.from_pretrained(MODEL_ID, cache_dir=str(CACHE)).eval()
        _MODEL["p"] = CLIPProcessor.from_pretrained(MODEL_ID, cache_dir=str(CACHE))
    return _MODEL["m"], _MODEL["p"]


def text_features(words: list[str], prompt: str = "photo") -> np.ndarray:
    import torch
    m, p = _load()
    with torch.no_grad():
        t = p(text=[PROMPTS[prompt].format(w) for w in words], return_tensors="pt", padding=True)
        f = m.get_text_features(**t)
        f = f.pooler_output if hasattr(f, "pooler_output") else f
        return torch.nn.functional.normalize(f, dim=-1).numpy()


def image_features(images: list[np.ndarray]) -> np.ndarray:
    """``images``: RGB uint8 arrays (H, W, 3)."""
    import torch
    from PIL import Image
    m, p = _load()
    with torch.no_grad():
        x = p(images=[Image.fromarray(i) for i in images], return_tensors="pt")
        f = m.get_image_features(**x)
        f = f.pooler_output if hasattr(f, "pooler_output") else f
        return torch.nn.functional.normalize(f, dim=-1).numpy()


def probabilities(images: list[np.ndarray], words: list[str], prompt: str = "photo") -> np.ndarray:
    """(n_images, n_words) softmax over the candidate words (CLIP's learned temperature)."""
    m, _p = _load()
    scale = float(m.logit_scale.exp())
    logits = scale * image_features(images) @ text_features(words, prompt).T
    logits -= logits.max(1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


def clip_check_video(path: Path, word: str, catalog_words: list[str], top_k: int = 1, frames: int = 3) -> tuple[bool, float]:
    """True when ``word`` is within the top ``top_k`` of ``catalog_words`` on the majority of ``frames`` sampled frames. -> (ok, mean prob)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ims = []
    for f in np.linspace(0.2, 0.8, frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f * max(n - 1, 0)))
        ok, im = cap.read()
        if ok:
            ims.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    cap.release()
    if not ims:
        return False, 0.0
    words = list(dict.fromkeys([word, *catalog_words]))
    pr = probabilities(ims, words)
    idx = words.index(word)
    ranks = (pr > pr[:, [idx]]).sum(1)                                   # how many words beat ``word`` on each frame
    return bool((ranks < top_k).sum() * 2 > len(ims)), float(pr[:, idx].mean())


PEOPLE = ["a person", "a woman", "a man", "a child", "a group of people", "a human face", "a human hand", "a brand logo", "text on a sign"]


def safe_check_video(path: Path, word: str, catalog_words: list[str], frames: int = 4, people_max: float = 0.12) -> tuple[bool, str]:
    """Stricter check for a kids' channel: ``word`` must be the TOP match on most sampled frames, and no frame may look like people,
    faces, hands, logos or text (their summed probability stays under ``people_max``). -> (ok, reason)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ims = []
    for f in np.linspace(0.1, 0.9, frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f * max(n - 1, 0)))
        ok, im = cap.read()
        if ok:
            ims.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    cap.release()
    if not ims:
        return False, "unreadable"
    words = list(dict.fromkeys([word, *catalog_words]))
    labels = words + PEOPLE
    pr = probabilities(ims, labels)
    people = pr[:, len(words):].sum(1)
    if float(people.max()) > people_max:
        return False, f"people/logo/text p={float(people.max()):.2f}"
    top1 = (pr[:, :len(words)].argmax(1) == 0)
    if top1.sum() * 2 <= len(ims):
        return False, f"not clearly a {word} (top-1 on {int(top1.sum())}/{len(ims)} frames)"
    return True, f"ok p={float(pr[:, 0].mean()):.2f}"


__all__ = ["OFFLINE_ONLY", "PEOPLE", "clip_check_video", "probabilities", "safe_check_video"]
