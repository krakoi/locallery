"""Development check: do embeddings still match those saved in the repository?

Run it after changing the model, image preparation or their dependencies. A mismatch
means that existing indexes no longer fit new searches: find out why. If the change
is intended, raise FORMAT in db.py and save new reference embeddings with --save.
"""

import argparse
import sys

import numpy as np

from .config import SOURCE_ROOT, Config
from .embedding import Embedder
from .images import read_picture

MEDIA = SOURCE_ROOT / "test/media"
REFERENCE = SOURCE_ROOT / "test/reference-embeddings.npz"
MINIMUM = 0.999
QUERIES = ("a cat", "a bowl of soup", "a beach at sunset")
IMAGES = (
    "animals/calico-cat.avif",
    "animals/tabby-cat.avif",
    "bicycle.avif",
    "food/chicken-noodle-soup.avif",
    "places/beach-sunset.avif",
    "places/city-night.avif",
    "steam-locomotive.avif",
    "sunflower.avif",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save", action="store_true", help="Save new reference embeddings"
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    embedder = Embedder(Config((), SOURCE_ROOT, device=args.device), reference=True)
    current = {query: embedder.embed(query=query) for query in QUERIES} | {
        path: embedder.embed(image=read_picture(MEDIA / path).bitmap) for path in IMAGES
    }
    if args.save:
        np.savez(REFERENCE, **current)
        print(f"Saved {len(current)} embeddings to {REFERENCE}")
        return
    with np.load(REFERENCE) as reference:
        if set(reference) != set(current):
            sys.exit("The reference covers other samples; save it again")
        matches = {name: float(current[name] @ reference[name]) for name in current}
    for name, match in matches.items():
        print(f"{match:.6f}  {name}")
    if min(matches.values()) < MINIMUM:
        sys.exit(f"Embeddings changed: a match is below {MINIMUM}. {__doc__}")


if __name__ == "__main__":
    main()
