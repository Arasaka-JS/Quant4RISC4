#!/usr/bin/env python3
import argparse
import csv
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SMP_ROOT = ROOT / "segmentation_models.pytorch"
DEFAULT_DATASET = ROOT / "datasets" / "oxford-pet"
DEFAULT_MODEL = ROOT / "models" / "segmentation_models" / "oripaklak_oxford-pet-segmentation"
DEFAULT_RESULTS = ROOT / "logs" / "Image_Segmentation" / "oxford_pet_diagnostic_grid.csv"

os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf_home"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch_home"))

if str(SMP_ROOT) not in sys.path:
    sys.path.insert(0, str(SMP_ROOT))

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

import segmentation_models_pytorch as smp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose Oxford Pet SMP model evaluation reproducibility.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--results-file", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--normalizations", nargs="+", default=["imagenet", "zero_one", "uint8", "uint8_imagenet", "minus_one_one", "bgr_zero_one"])
    parser.add_argument("--mask-modes", nargs="+", default=["smp", "foreground_only", "ignore_border", "border_only", "inverted_smp"])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    return parser.parse_args()


class OxfordPetGridDataset(Dataset):
    def __init__(self, root: Path, split: str, image_size: int, normalization: str, mask_mode: str) -> None:
        self.root = root
        self.image_size = image_size
        self.normalization = normalization
        self.mask_mode = mask_mode
        self.normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        split_file = root / "annotations" / ("test.txt" if split == "test" else "trainval.txt")
        filenames = [line.split()[0] for line in split_file.read_text().splitlines() if line.strip()]
        if split == "train":
            filenames = [name for index, name in enumerate(filenames) if index % 10 != 0]
        elif split == "val":
            filenames = [name for index, name in enumerate(filenames) if index % 10 == 0]
        image_dir = root / "images"
        mask_dir = root / "annotations" / "trimaps"
        self.filenames = [
            name for name in filenames if (image_dir / f"{name}.jpg").exists() and (mask_dir / f"{name}.png").exists()
        ]

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        name = self.filenames[index]
        image = Image.open(self.root / "images" / f"{name}.jpg").convert("RGB")
        trimap = Image.open(self.root / "annotations" / "trimaps" / f"{name}.png")
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        trimap = trimap.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)

        image_tensor = transforms.functional.pil_to_tensor(image).float()
        if self.normalization in {"zero_one", "imagenet"}:
            image_tensor = image_tensor / 255.0
        if self.normalization == "imagenet":
            image_tensor = self.normalize(image_tensor)
        if self.normalization == "uint8_imagenet":
            image_tensor = self.normalize(image_tensor)
        if self.normalization == "minus_one_one":
            image_tensor = image_tensor / 127.5 - 1.0
        if self.normalization == "bgr_zero_one":
            image_tensor = image_tensor[[2, 1, 0]] / 255.0

        trimap_tensor = torch.as_tensor(list(trimap.getdata()), dtype=torch.long).view(self.image_size, self.image_size)
        ignore = torch.zeros_like(trimap_tensor, dtype=torch.bool)
        if self.mask_mode == "smp":
            mask = torch.where(trimap_tensor == 2, 0, 1)
        elif self.mask_mode == "foreground_only":
            mask = (trimap_tensor == 1).long()
        elif self.mask_mode == "ignore_border":
            mask = (trimap_tensor == 1).long()
            ignore = trimap_tensor == 3
        elif self.mask_mode == "border_only":
            mask = (trimap_tensor == 3).long()
        elif self.mask_mode == "inverted_smp":
            mask = torch.where(trimap_tensor == 2, 1, 0)
        else:
            raise ValueError(f"Unknown mask mode: {self.mask_mode}")
        return image_tensor, mask.unsqueeze(0), ignore.unsqueeze(0)


def evaluate(model, loader, device: torch.device, threshold: float) -> dict:
    tp_batches = []
    fp_batches = []
    fn_batches = []
    tn_batches = []
    with torch.no_grad():
        for images, masks, ignore in loader:
            images = images.to(device=device, non_blocking=True)
            masks = masks.to(device=device, non_blocking=True).long()
            ignore = ignore.to(device=device, non_blocking=True)
            logits = model(images)
            if logits.shape[-2:] != masks.shape[-2:]:
                logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
            preds = (logits.sigmoid() > threshold).long()
            if ignore.any():
                preds = preds.masked_fill(ignore, 0)
                masks = masks.masked_fill(ignore, 0)
            tp, fp, fn, tn = smp.metrics.get_stats(preds, masks, mode="binary")
            tp_batches.append(tp.cpu())
            fp_batches.append(fp.cpu())
            fn_batches.append(fn.cpu())
            tn_batches.append(tn.cpu())
    tp = torch.cat(tp_batches)
    fp = torch.cat(fp_batches)
    fn = torch.cat(fn_batches)
    tn = torch.cat(tn_batches)
    return {
        "dataset_iou": float(smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro")),
        "per_image_iou": float(smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro-imagewise")),
        "pixel_accuracy": float((tp.sum() + tn.sum()) / (tp.sum() + fp.sum() + fn.sum() + tn.sum())),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model = smp.from_pretrained(str(args.model)).to(device).eval()
    rows = []
    splits = args.splits
    normalizations = args.normalizations
    mask_modes = args.mask_modes
    thresholds = args.thresholds
    for split in splits:
        for normalization in normalizations:
            for mask_mode in mask_modes:
                dataset = OxfordPetGridDataset(args.dataset, split, args.imgsz, normalization, mask_mode)
                if args.limit is not None:
                    dataset = Subset(dataset, list(range(min(args.limit, len(dataset)))))
                loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
                for threshold in thresholds:
                    metrics = evaluate(model, loader, device, threshold)
                    row = {
                        "split": split,
                        "normalization": normalization,
                        "mask_mode": mask_mode,
                        "threshold": threshold,
                        "samples": len(dataset),
                        **metrics,
                    }
                    rows.append(row)
                    print(row, flush=True)
    args.results_file.parent.mkdir(parents=True, exist_ok=True)
    with args.results_file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    best = max(rows, key=lambda item: item["dataset_iou"])
    print(f"best={best}", flush=True)


if __name__ == "__main__":
    main()
