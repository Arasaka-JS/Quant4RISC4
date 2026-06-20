#!/usr/bin/env python3
import argparse
import json
import shutil
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path("/home/kris/workspace/sunkaiwei/Quant/Quant4RISC5/datasets/imagenet-1k/train_calib_5_per_class")
DEFAULT_CACHE = Path("/home/kris/workspace/sunkaiwei/Quant/Quant4RISC5/datasets/hf_datasets_cache")
DEFAULT_SYNSETS = ROOT / "pytorch-image-models" / "timm" / "data" / "_info" / "imagenet_synsets.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream a small class-balanced ImageNet-1K train calibration set from Hugging Face."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--dataset", default="ILSVRC/imagenet-1k")
    parser.add_argument("--split", default="train")
    parser.add_argument("--per-class", type=int, default=5, help="Images to save for each ImageNet class.")
    parser.add_argument("--num-classes", type=int, default=1000, help="Expected number of classes.")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality for saved RGB images.")
    parser.add_argument("--overwrite", action="store_true", help="Delete output before downloading.")
    return parser.parse_args()


def read_synsets(path: Path) -> list[str]:
    synsets = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(synsets) != 1000:
        raise SystemExit(f"Expected 1000 ImageNet synsets in {path}, got {len(synsets)}")
    return synsets


def existing_counts(output: Path) -> Counter:
    counts = Counter()
    if not output.exists():
        return counts
    for class_dir in output.iterdir():
        if not class_dir.is_dir():
            continue
        counts[class_dir.name] = sum(1 for path in class_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg"})
    return counts


def main() -> None:
    args = parse_args()
    if args.per_class <= 0:
        raise SystemExit("--per-class must be positive")
    if args.num_classes <= 0:
        raise SystemExit("--num-classes must be positive")
    if not 1 <= args.quality <= 100:
        raise SystemExit("--quality must be in [1, 100]")
    if args.output.exists() and args.overwrite:
        shutil.rmtree(args.output)

    args.output.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    synsets = read_synsets(DEFAULT_SYNSETS)
    counts = existing_counts(args.output)
    target_total = args.per_class * args.num_classes
    saved = sum(min(counts[synset], args.per_class) for synset in synsets[: args.num_classes])

    print(
        f"Streaming {args.dataset} split={args.split}; target={target_total} "
        f"({args.per_class}/class) output={args.output}",
        flush=True,
    )
    if saved >= target_total:
        print(f"Output already has at least {args.per_class}/class for {args.num_classes} classes.", flush=True)
        return

    dataset = load_dataset(args.dataset, split=args.split, streaming=True, cache_dir=str(args.cache_dir))
    manifest_path = args.output / "manifest.jsonl"
    start_time = time.monotonic()
    seen = 0

    with manifest_path.open("a") as manifest:
        for sample in dataset:
            seen += 1
            label = int(sample["label"])
            if label >= args.num_classes:
                continue
            synset = synsets[label]
            if counts[synset] >= args.per_class:
                if saved >= target_total:
                    break
                continue

            class_dir = args.output / synset
            class_dir.mkdir(parents=True, exist_ok=True)
            image_index = counts[synset]
            output_path = class_dir / f"{image_index:03d}.JPEG"

            image = sample["image"]
            if image.mode != "RGB":
                image = image.convert("RGB")
            image.save(output_path, format="JPEG", quality=args.quality)

            counts[synset] += 1
            saved += 1
            manifest.write(
                json.dumps(
                    {
                        "rel_path": str(output_path.relative_to(args.output)),
                        "label": label,
                        "synset": synset,
                        "source_index": seen - 1,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
            manifest.flush()

            if saved % 100 == 0 or saved == target_total:
                elapsed = time.monotonic() - start_time
                speed = saved / elapsed if elapsed > 0 else 0.0
                print(f"saved {saved}/{target_total} | seen {seen} | {speed:.2f} img/s", flush=True)

            if saved >= target_total:
                break

    missing = [synset for synset in synsets[: args.num_classes] if counts[synset] < args.per_class]
    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "output": str(args.output),
        "per_class": args.per_class,
        "num_classes": args.num_classes,
        "target_total": target_total,
        "saved_total": saved,
        "seen_total": seen,
        "missing_classes": missing,
    }
    (args.output / "calib_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n")
    if missing:
        raise SystemExit(f"Only saved {saved}/{target_total}; {len(missing)} classes are incomplete.")
    print(f"Wrote ImageNet-1K train calibration set to {args.output}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
