#!/usr/bin/env python3
import argparse
import io
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HF_DATA = (
    ROOT
    / "models"
    / "hf_home"
    / "hub"
    / "datasets--ILSVRC--imagenet-1k"
    / "snapshots"
    / "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
    / "data"
)
DEFAULT_OUTPUT = ROOT / "datasets" / "imagenet-1k" / "train_calib_1024"
DEFAULT_CLASS_MAP = ROOT / "datasets" / "imagenet-1k" / "class_map.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample ImageNet-1K train images from already cached Hugging Face parquet shards. "
            "This script does not download missing shards."
        )
    )
    parser.add_argument("--hf-data", type=Path, default=DEFAULT_HF_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--class-map", type=Path, default=DEFAULT_CLASS_MAP)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=None, help="Default: generate a fresh random seed.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_class_names(path: Path) -> list[str]:
    names = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        names.append(line.split(",", 1)[0])
    if len(names) != 1000:
        raise SystemExit(f"Expected 1000 ImageNet class names in {path}, got {len(names)}")
    return names


def safe_class_dir(name: str) -> str:
    return name.replace("/", "_")


def get_cached_shards(hf_data: Path) -> list[Path]:
    shards = sorted(hf_data.glob("train-*.parquet"))
    if not shards:
        raise SystemExit(f"No cached train parquet shards found in {hf_data}")
    missing = [p for p in shards if not p.exists()]
    if missing:
        raise SystemExit("Cached shard list contains missing files; aborting to avoid downloads.")
    return shards


def collect_row_ranges(shards: list[Path]) -> tuple[list[dict], int]:
    ranges = []
    global_start = 0
    for shard_idx, shard in enumerate(shards):
        pf = pq.ParquetFile(shard)
        for row_group_idx in range(pf.num_row_groups):
            row_count = pf.metadata.row_group(row_group_idx).num_rows
            ranges.append(
                {
                    "shard_idx": shard_idx,
                    "shard": shard,
                    "row_group_idx": row_group_idx,
                    "global_start": global_start,
                    "global_end": global_start + row_count,
                }
            )
            global_start += row_count
    return ranges, global_start


def locate_rows(ranges: list[dict], selected: list[int]) -> dict[tuple[int, int], list[tuple[int, int]]]:
    grouped = defaultdict(list)
    range_idx = 0
    for global_row in sorted(selected):
        while not (ranges[range_idx]["global_start"] <= global_row < ranges[range_idx]["global_end"]):
            range_idx += 1
        entry = ranges[range_idx]
        row_in_group = global_row - entry["global_start"]
        grouped[(entry["shard_idx"], entry["row_group_idx"])].append((row_in_group, global_row))
    return grouped


def main() -> None:
    args = parse_args()
    if args.count <= 0:
        raise SystemExit("--count must be positive")
    if args.output.exists():
        if not args.overwrite:
            raise SystemExit(f"Output exists: {args.output}; use --overwrite to replace it.")
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)

    class_names = read_class_names(args.class_map)
    shards = get_cached_shards(args.hf_data)
    ranges, total_rows = collect_row_ranges(shards)
    if args.count > total_rows:
        raise SystemExit(f"Requested {args.count} samples, but only {total_rows} cached rows are available")

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**63)
    rng = random.Random(seed)
    selected = rng.sample(range(total_rows), args.count)
    output_order = selected[:]
    rng.shuffle(output_order)
    order_by_global_row = {global_row: out_idx for out_idx, global_row in enumerate(output_order)}
    grouped = locate_rows(ranges, selected)

    manifest_rows = []
    saved = 0
    start_time = time.monotonic()
    for (shard_idx, row_group_idx), row_specs in sorted(grouped.items()):
        shard = shards[shard_idx]
        pf = pq.ParquetFile(shard)
        table = pf.read_row_group(row_group_idx, columns=["image", "label"])
        images = table.column("image")
        labels = table.column("label")
        row_specs_by_output = sorted(
            row_specs,
            key=lambda item: order_by_global_row[item[1]],
        )
        for row_in_group, global_row in row_specs_by_output:
            output_idx = order_by_global_row[global_row]
            label = int(labels[row_in_group].as_py())
            class_name = safe_class_dir(class_names[label])
            image_value = images[row_in_group].as_py()
            image_bytes = image_value["bytes"]

            class_dir = args.output / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            rel_path = Path(class_name) / f"{output_idx:05d}_{shard.stem}_row{global_row:08d}.JPEG"
            output_path = args.output / rel_path
            with Image.open(io.BytesIO(image_bytes)) as image:
                if image.mode != "RGB":
                    image = image.convert("RGB")
                image.save(output_path, format="JPEG", quality=95)

            manifest_rows.append(
                (
                    output_idx,
                    str(rel_path),
                    label,
                    class_name,
                    shard.name,
                    row_group_idx,
                    global_row,
                )
            )
            saved += 1
            if saved % 128 == 0 or saved == args.count:
                elapsed = time.monotonic() - start_time
                print(f"saved {saved}/{args.count} | elapsed {elapsed:.1f}s", flush=True)

    manifest_rows.sort(key=lambda row: row[0])
    manifest = args.output / "manifest.tsv"
    with manifest.open("w") as f:
        f.write("output_index\trel_path\tlabel\tclass_name\tshard\trow_group\tglobal_row\n")
        for row in manifest_rows:
            f.write("\t".join(str(value) for value in row) + "\n")

    (args.output / "sample_info.txt").write_text(
        "\n".join(
            [
                f"count={args.count}",
                f"seed={seed}",
                f"cached_train_shards={len(shards)}",
                f"cached_train_rows={total_rows}",
                f"source={args.hf_data}",
            ]
        )
        + "\n"
    )
    print(f"Wrote {args.count} sampled train images to {args.output}")
    print(f"Manifest: {manifest}")
    print(f"Seed: {seed}")


if __name__ == "__main__":
    main()
