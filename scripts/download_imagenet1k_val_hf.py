import argparse
import logging
import time
from pathlib import Path

from datasets import load_dataset
from datasets.utils.logging import set_verbosity_info
from huggingface_hub.utils import logging as hf_logging


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "datasets" / "imagenet-1k" / "val"
DEFAULT_CACHE = ROOT / "datasets" / "hf_datasets_cache"
DEFAULT_SYNSETS = ROOT / "pytorch-image-models" / "timm" / "data" / "_info" / "imagenet_synsets.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download ImageNet-1K validation split from Hugging Face.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--dataset", default="ILSVRC/imagenet-1k")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for smoke tests; 0 means all samples.")
    return parser.parse_args()


def read_imagenet_synsets() -> list[str]:
    return [line.strip() for line in DEFAULT_SYNSETS.read_text().splitlines() if line.strip()]


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO)
    set_verbosity_info()
    hf_logging.set_verbosity_info()

    data_files = {args.split: f"hf://datasets/{args.dataset}/data/validation-*.parquet"}
    print(
        f"Loading validation parquet files only: dataset={args.dataset} split={args.split} "
        f"cache_dir={args.cache_dir}",
        flush=True,
    )
    ds = load_dataset("parquet", data_files=data_files, split=args.split, cache_dir=str(args.cache_dir))
    print(f"Dataset loaded: {len(ds)} samples", flush=True)
    label_names = getattr(ds.features.get("label"), "names", None) or read_imagenet_synsets()

    total = len(ds) if args.limit <= 0 else min(args.limit, len(ds))
    start_time = time.monotonic()
    for idx, sample in enumerate(ds):
        if args.limit > 0 and idx >= args.limit:
            break

        label = int(sample["label"])
        class_name = label_names[label]
        class_dir = args.output / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        image = sample["image"]
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(class_dir / f"{idx:08d}.JPEG", quality=95)

        saved = idx + 1
        elapsed = time.monotonic() - start_time
        speed = saved / elapsed if elapsed > 0 else 0.0
        remaining = (total - saved) / speed if speed > 0 else 0.0
        print(
            f"saved {saved}/{total} | {speed:.2f} img/s | "
            f"elapsed {elapsed / 60:.1f} min | eta {remaining / 60:.1f} min",
            flush=True,
        )

    print(f"ImageNet-1K val written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
