"""Download the animated 3D cast for the dance scenes: CC0 characters by Quaternius from Poly Pizza -> assets/characters/<id>.glb
(+ credits.json). Re-run any time; files already there are kept. Needs POLY_PIZZA (API key) in .env.

    python tools/fetch_characters.py
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.assets.polypizza import search  # noqa: E402

OUT = ROOT / "assets" / "characters"
# (poly.pizza id, name, the search word that lists it). Only CC0, only child-friendly characters (no weapons / monsters / zombies).
CAST = [
    ("irZjWFARyl", "bunny", "cute character"), ("cMsI6FDhNx", "rabbit_blond", "cute character"),
    ("RPZ9gxcFL3", "rabbit_cyan", "cute character"), ("SwKX8OIlw8", "rabbit_pigtails", "cute character"),
    ("mKev485XTR", "rabbit", "cute character"), ("IGn9lhdama", "cactoro", "cute character"),
    ("2f54vbV0In", "cat", "cat"), ("qKICY6xla2", "cat2", "cat"), ("LH96IMq0rE", "chick", "chick"),
    ("q1uJ28Hs8T", "panda", "animated character"), ("wuerCFCWNR", "dino", "dino"), ("y4kJh8EeYS", "blob", "monster"),
    ("2kUk0QqpCg", "dog", "dog"), ("j4rVPvxyLg", "monkroose", "monkey"), ("sUTLXji0aL", "alien", "monster"),
    ("37wofOCOzG", "frog", "frog"), ("K1IczhnvQ5", "cube_guy", "cute character"), ("OgeSH89Nmx", "astronaut", "animated character"),
    ("kKtL4zvS3n", "platformer", "animated character"), ("Z3RCoCYss4", "chicken", "chick"),
    ("y4wdQpg767", "shiba", "animated animal"), ("wcWiuEqwzq", "husky", "animated animal"), ("bCVFD48i2l", "alpaca", "animated animal"),
    ("26zM1outCr", "cow", "animated animal"), ("qvTrSG9pZF", "horse", "animated animal"), ("T6Cs7tmMHJ", "deer", "animated animal"),
]


def anim_names(glb: Path) -> list[str]:
    b = glb.read_bytes()
    n = struct.unpack_from("<I", b, 12)[0]
    return [a.get("name", "") for a in json.loads(b[20:20 + n]).get("animations", [])]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    credits_p = OUT / "credits.json"
    credits = json.loads(credits_p.read_text(encoding="utf-8")) if credits_p.exists() else {}
    by_query: dict[str, list[dict]] = {}
    for pid, name, query in CAST:
        p = OUT / f"{name}.glb"
        if p.exists() and name in credits:
            continue
        if query not in by_query:
            by_query[query] = search(query, limit=32)
        hit = next((r for r in by_query[query] if r.get("ID") == pid), None)
        if hit is None:
            print(f"  {name}: not found in search '{query}'")
            continue
        if "CC0" not in hit.get("Licence", ""):
            print(f"  {name}: skipped, licence {hit.get('Licence')}")
            continue
        p.write_bytes(requests.get(hit["Download"], timeout=120).content)
        credits[name] = {"id": pid, "title": hit.get("Title"), "creator": hit.get("Creator", {}).get("Username"),
                         "licence": hit.get("Licence"), "url": f"https://poly.pizza/m/{pid}", "animations": anim_names(p)}
        print(f"  {name}: {p.stat().st_size // 1024} KB, {len(credits[name]['animations'])} animations")
    credits_p.write_text(json.dumps(credits, indent=1), encoding="utf-8")
    print(f"{len(credits)} characters in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
