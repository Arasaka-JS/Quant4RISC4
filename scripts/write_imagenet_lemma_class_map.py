#!/usr/bin/env python3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INFO_DIR = ROOT / "pytorch-image-models" / "timm" / "data" / "_info"
SYNSETS = INFO_DIR / "imagenet_synsets.txt"
SYNSET_TO_LEMMA = INFO_DIR / "imagenet_synset_to_lemma.txt"
OUTPUT = ROOT / "datasets" / "imagenet-1k" / "class_map.txt"


def main() -> None:
    synsets = [line.strip() for line in SYNSETS.read_text().splitlines() if line.strip()]
    lemma_by_synset = {}
    for line in SYNSET_TO_LEMMA.read_text().splitlines():
        synset, lemma = line.split("\t", 1)
        lemma_by_synset[synset] = lemma

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("".join(f"{lemma_by_synset[synset]}\n" for synset in synsets))
    print(f"Wrote {len(synsets)} classes to {OUTPUT}")


if __name__ == "__main__":
    main()
