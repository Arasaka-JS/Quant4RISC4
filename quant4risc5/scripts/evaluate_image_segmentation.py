#!/usr/bin/env python3
import argparse
import copy
import csv
import json
import os
import re
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SMP_ROOT = ROOT / "segmentation_models.pytorch"
DEFAULT_DATASET = ROOT / "datasets" / "coco8-seg"
DEFAULT_RESULTS = ROOT / "logs" / "Image_Segmentation" / "eval_results.csv"
DEFAULT_HF_HOME = ROOT / "models" / "hf_home"
DEFAULT_TORCH_HOME = ROOT / "models" / "torch_home"
DEFAULT_EXP_ROOT = ROOT / "exp"
DEFAULT_MODEL_DIR = ROOT / "models" / "segmentation_models"
DEFAULT_MASKRCNN_CHECKPOINT = DEFAULT_MODEL_DIR / "maskrcnn_resnet50_fpn_coco_v1.pth"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SMP_ROOT) not in sys.path:
    sys.path.insert(0, str(SMP_ROOT))

import torch
from torch import nn
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.datasets import SimpleOxfordPetDataset

from quant4risc5.quantization import apply_quantization, load_quant_config, profile_model, quantization_model_summary
from quant4risc5.quantization.api import dequantize_model_output, freeze_quantization
from quant4risc5.quantization.nvidia import apply_nvidia_quantization, calibrate_nvidia_model, nvidia_quant_summary
from quant4risc5.quantization.profiling import print_layers, save_layers


MODEL_DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

COCO80_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a segmentation_models.pytorch semantic segmentation model.")
    parser.add_argument("--backend", choices=("smp", "torchvision-maskrcnn"), default="smp")
    parser.add_argument("--arch", default="unet", help="SMP architecture, e.g. unet or unetplusplus")
    parser.add_argument("--model", default=None, help="Alias for --arch, kept consistent with other eval scripts")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory for local SMP checkpoints")
    parser.add_argument("--hub-model", default=None, help="Optional Hugging Face SMP model repo or local save_pretrained directory")
    parser.add_argument("--encoder", default="resnet34", help="SMP encoder name")
    parser.add_argument("--encoder-weights", default="imagenet", help="SMP encoder weights, or 'none'")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional local model state_dict checkpoint")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="YOLO segmentation dataset root")
    parser.add_argument("--dataset-format", choices=("yolo", "oxford-pet"), default="yolo")
    parser.add_argument("--calibration-dataset", type=Path, default=None, help="Optional YOLO segmentation dataset for calibration")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"), help="Dataset split to evaluate")
    parser.add_argument("--calibration-split", default=None, choices=("train", "val", "test"), help="Dataset split to calibrate")
    parser.add_argument("--mode", choices=("100", "all"), default="100", help="Evaluate 100 images or all images")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--calibration-batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--num-classes", type=int, default=80, help="Number of foreground classes")
    parser.add_argument("--binary-threshold", type=float, default=0.5, help="Sigmoid threshold for binary segmentation")
    parser.add_argument("--detection-score-threshold", type=float, default=0.5, help="Score threshold for Mask R-CNN detections")
    parser.add_argument("--detection-mask-threshold", type=float, default=0.5, help="Mask threshold for Mask R-CNN instances")
    parser.add_argument("--input-normalization", choices=("imagenet", "none", "uint8-imagenet"), default="imagenet")
    parser.add_argument("--mask-mode", choices=("smp", "foreground-only", "ignore-border"), default="smp")
    parser.add_argument("--model-dtype", choices=tuple(MODEL_DTYPES), default="fp16" if torch.cuda.is_available() else "fp32")
    parser.add_argument("--amp", action="store_true", help="Use torch autocast mixed precision")
    parser.add_argument("--quant-config", type=Path, default=None, help="Optional YAML quantization config")
    parser.add_argument("--quant-backend", choices=("framework", "nvidia"), default="framework")
    parser.add_argument("--experiment", default=None, help="Experiment name under exp/, e.g. seg")
    parser.add_argument("--exp-root", type=Path, default=DEFAULT_EXP_ROOT, help="Root directory containing experiments")
    parser.add_argument("--exp-dir", type=Path, default=None, help="Explicit experiment directory")
    parser.add_argument("--calibration-batches", type=int, default=None, help="Override quant calibration batches")
    parser.add_argument("--print-quant-layers", action="store_true", help="Print Conv/Linear layer names and shapes")
    parser.add_argument("--save-quant-layers", type=Path, default=None, help="Save Conv/Linear layer inventory as JSON")
    parser.add_argument("--results-file", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--results-format", choices=("csv", "json"), default="csv")
    return parser.parse_args()


def resolve_exp_dir(args: argparse.Namespace) -> Path | None:
    if args.exp_dir is not None:
        return args.exp_dir
    if args.experiment:
        return args.exp_root / args.experiment
    return None


def model_dtype(args: argparse.Namespace) -> torch.dtype:
    return MODEL_DTYPES[args.model_dtype]


def _operator_config_files(config_dir: Path) -> list[Path]:
    operators_dir = config_dir / "operators"
    if operators_dir.exists():
        return sorted(operators_dir.glob("*.yaml"))
    return sorted(path for path in config_dir.glob("*.yaml") if path.name != "template.yaml")


def _safe_operator_filename(name: str) -> str:
    return re.sub(r"[/\\]+", "_", name)


def _load_template(config_dir: Path) -> dict:
    template_path = config_dir / "template.yaml"
    if not template_path.exists():
        raise FileNotFoundError(f"Experiment template not found: {template_path}")
    return load_quant_config(template_path)


def _op_from_config(data: dict) -> dict:
    return data.get("QLinearOp") or data.get("QConvOp") or data


def _template_op(template: dict, layer_type: str) -> dict:
    if layer_type == "Linear" and "QLinearOp" in template:
        return template["QLinearOp"]
    if layer_type == "Conv2d" and "QConvOp" in template:
        return template["QConvOp"]
    return _op_from_config(template)


def _layer_to_operator_config(template: dict, layer: dict) -> dict:
    is_linear = layer["type"] == "Linear"
    dtype_name = "fp16" if layer.get("model_dtype") == "fp16" else "fp32"
    op = copy.deepcopy(_template_op(template, layer["type"]))
    op["op_type"] = "QLinear" if is_linear else "QConv"
    op["name"] = layer["name"]
    op["role"] = layer["name"].split(".")[-1]
    activation = op.setdefault("activation", {})
    activation["source_dtype"] = dtype_name
    pre_float_cast = activation.setdefault("pre_float_cast", {})
    pre_float_cast["enabled"] = dtype_name != "fp32"
    pre_float_cast["dtype"] = dtype_name
    activation.setdefault("quant", {})["scale_dtype"] = dtype_name
    op.setdefault("bias", {})["enabled"] = bool(layer.get("bias", False))
    op.setdefault("bias", {})["dtype"] = dtype_name
    op.setdefault("weight", {}).setdefault("quant", {})["scale_dtype"] = dtype_name
    op.setdefault("compute", {}).setdefault("float_cast", {})["output_dtype"] = dtype_name
    op.setdefault("dequant", {})["output_dtype"] = dtype_name
    if not is_linear:
        op.setdefault("compute", {})["kernel_type"] = "conv2d"
    return {"QLinearOp" if is_linear else "QConvOp": op}


def ensure_experiment_operator_configs(exp_dir: Path, quant_layers: list[dict], dtype_name: str) -> tuple[list[Path], int]:
    config_dir = exp_dir / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    existing = _operator_config_files(config_dir)
    existing_names = {path.stem for path in existing}
    missing_layers = [layer for layer in quant_layers if _safe_operator_filename(layer["name"]) not in existing_names]
    if not missing_layers:
        return existing, 0

    template = _load_template(config_dir)
    operators_dir = config_dir / "operators"
    operators_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    for layer in missing_layers:
        path = operators_dir / f"{_safe_operator_filename(layer['name'])}.yaml"
        data = _layer_to_operator_config(template, {**layer, "model_dtype": dtype_name})
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        generated.append(path)
    return _operator_config_files(config_dir), len(generated)


def load_experiment_quant_config(exp_dir: Path) -> dict:
    config_dir = exp_dir / "config"
    operators = []
    for path in _operator_config_files(config_dir):
        data = load_quant_config(path)
        op = _op_from_config(data)
        if op.get("name"):
            operators.append(op)
    return {
        "quantization": {
            "enabled": bool(operators),
            "algorithm": "static_symmetric_int8_fake_quant",
            "calibration": {"enabled": True, "num_batches": 10},
        },
        "layer_selection": {"types": ["Conv2d", "Linear"]},
        "operators": operators,
    }


class YoloSegmentationDataset(Dataset):
    def __init__(self, root: Path, split: str, image_size: int, num_classes: int, normalize: bool = True) -> None:
        self.root = root
        self.split = split
        self.image_size = image_size
        self.num_classes = num_classes
        self.image_dir = root / "images" / split
        self.label_dir = root / "labels" / split
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image split directory not found: {self.image_dir}")
        if not self.label_dir.exists():
            raise FileNotFoundError(f"Label split directory not found: {self.label_dir}")
        self.images = sorted(path for path in self.image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.images:
            raise FileNotFoundError(f"No images found in {self.image_dir}")
        transform_steps = [
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ]
        if normalize:
            transform_steps.append(transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)))
        self.image_transform = transforms.Compose(transform_steps)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path = self.images[index]
        image = Image.open(image_path).convert("RGB")
        mask = self._load_mask(image_path.with_suffix(".txt").name, image.size)
        return self.image_transform(image), mask

    def _load_mask(self, label_name: str, original_size: tuple[int, int]) -> torch.Tensor:
        width, height = original_size
        label_path = self.label_dir / label_name
        mask_image = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask_image)
        if label_path.exists():
            for line in label_path.read_text().splitlines():
                values = line.split()
                if len(values) < 7:
                    continue
                class_id = int(float(values[0]))
                if class_id < 0 or class_id >= self.num_classes:
                    continue
                coords = [float(value) for value in values[1:]]
                if len(coords) % 2 != 0:
                    coords = coords[:-1]
                points = [(coords[i] * width, coords[i + 1] * height) for i in range(0, len(coords), 2)]
                if len(points) >= 3:
                    draw.polygon(points, fill=class_id + 1)
        mask_image = mask_image.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
        return torch.as_tensor(list(mask_image.getdata()), dtype=torch.long).view(self.image_size, self.image_size)


def build_loader(root: Path, split: str, image_size: int, num_classes: int, batch_size: int, workers: int, mode: str, device: str):
    dataset = YoloSegmentationDataset(root, split, image_size, num_classes)
    if mode == "100":
        dataset = Subset(dataset, list(range(min(100, len(dataset)))))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.startswith("cuda"),
    )
    return loader, len(dataset)


def dataset_num_classes(dataset: Dataset) -> int:
    if isinstance(dataset, Subset):
        return dataset_num_classes(dataset.dataset)
    return dataset.num_classes


class OxfordPetBinaryDataset(Dataset):
    def __init__(self, root: Path, split: str, image_size: int, mask_mode: str) -> None:
        mode = "test" if split == "test" else "valid" if split == "val" else split
        self.dataset = SimpleOxfordPetDataset(str(root), mode=mode)
        images_dir = root / "images"
        trimaps_dir = root / "annotations" / "trimaps"
        self.dataset.filenames = [
            name
            for name in self.dataset.filenames
            if (images_dir / f"{name}.jpg").exists() and (trimaps_dir / f"{name}.png").exists()
        ]
        self.image_size = image_size
        self.num_classes = 1
        self.normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        self.input_normalization = "imagenet"
        self.mask_mode = mask_mode

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.dataset[index]
        image = torch.as_tensor(sample["image"], dtype=torch.float32) / 255.0
        if self.image_size != 256:
            image = F.interpolate(image.unsqueeze(0), size=(self.image_size, self.image_size), mode="bilinear", align_corners=False).squeeze(0)
        if self.input_normalization == "imagenet":
            image = self.normalize(image)
        elif self.input_normalization == "uint8-imagenet":
            image = image * 255.0
            image = self.normalize(image)
        trimap = torch.as_tensor(sample["trimap"], dtype=torch.long)
        ignore = torch.zeros_like(trimap, dtype=torch.bool)
        if self.mask_mode == "foreground-only":
            mask = (trimap == 1).float()
        elif self.mask_mode == "ignore-border":
            mask = (trimap == 1).float()
            ignore = trimap == 3
        else:
            mask = torch.as_tensor(sample["mask"], dtype=torch.float32)
        if self.image_size != 256:
            mask = F.interpolate(mask.unsqueeze(0), size=(self.image_size, self.image_size), mode="nearest").squeeze(0)
            ignore = F.interpolate(ignore.float().unsqueeze(0), size=(self.image_size, self.image_size), mode="nearest").squeeze(0).bool()
        return image, mask, ignore


def build_segmentation_loader(args: argparse.Namespace, root: Path, split: str, batch_size: int, mode: str):
    if args.dataset_format == "oxford-pet":
        dataset = OxfordPetBinaryDataset(root, split, args.imgsz, args.mask_mode)
        dataset.input_normalization = args.input_normalization
    else:
        dataset = YoloSegmentationDataset(root, split, args.imgsz, args.num_classes, normalize=args.backend == "smp")
    if mode == "100":
        dataset = Subset(dataset, list(range(min(100, len(dataset)))))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    return loader, len(dataset)


def create_smp_model(args: argparse.Namespace) -> torch.nn.Module:
    if args.hub_model is not None:
        return smp.from_pretrained(args.hub_model)

    arch = args.model or args.arch
    checkpoint = None
    checkpoint_path = resolve_checkpoint(args.checkpoint, arch, args.encoder, args.encoder_weights, args.num_classes, args.model_dir)
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            arch = checkpoint.get("arch", arch)
            args.encoder = checkpoint.get("encoder", args.encoder)
            args.encoder_weights = checkpoint.get("encoder_weights", args.encoder_weights)
            args.num_classes = int(checkpoint.get("num_classes", args.num_classes))
    encoder_weights = None if args.encoder_weights.lower() in {"", "none", "null"} else args.encoder_weights
    model = smp.create_model(
        arch=arch,
        encoder_name=args.encoder,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1 if args.dataset_format == "oxford-pet" else args.num_classes + 1,
    )
    if checkpoint is not None:
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model.load_state_dict(state_dict)
    return model


class DetectionModelWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor):
        return self.model(list(images))


def coco_label_to_yolo_class() -> dict[int, int]:
    categories = MaskRCNN_ResNet50_FPN_Weights.COCO_V1.meta.get("categories", [])
    return {label_idx: COCO80_NAMES.index(name) + 1 for label_idx, name in enumerate(categories) if name in COCO80_NAMES}


def create_maskrcnn_model(args: argparse.Namespace) -> torch.nn.Module:
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=91)
    checkpoint_path = args.checkpoint or DEFAULT_MASKRCNN_CHECKPOINT
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model.load_state_dict(state_dict)
    else:
        model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1)
    return DetectionModelWrapper(model)


def create_model(args: argparse.Namespace) -> torch.nn.Module:
    if args.backend == "torchvision-maskrcnn":
        if args.dataset_format != "yolo":
            raise ValueError("torchvision-maskrcnn backend only supports YOLO/COCO-style segmentation datasets")
        return create_maskrcnn_model(args)
    return create_smp_model(args)


def checkpoint_name(arch: str, encoder: str, encoder_weights: str, num_classes: int) -> str:
    weights = encoder_weights or "none"
    return f"{arch}_{encoder}_{weights}_classes{num_classes + 1}.pth".replace("/", "_")


def resolve_checkpoint(checkpoint: Path | None, arch: str, encoder: str, encoder_weights: str, num_classes: int, model_dir: Path) -> Path | None:
    if checkpoint is not None:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint
    local_checkpoint = model_dir / checkpoint_name(arch, encoder, encoder_weights, num_classes)
    if local_checkpoint.exists():
        return local_checkpoint
    return None


def calibrate_segmentation_model(model: torch.nn.Module, loader, device: torch.device, num_batches: int, dtype: torch.dtype) -> None:
    if num_batches <= 0:
        freeze_quantization(model)
        return
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            images = batch[0]
            images = images.to(device=device, dtype=dtype, non_blocking=True)
            dequantize_model_output(model(images))
            if batch_idx >= num_batches:
                break
    freeze_quantization(model)
    model.train(was_training)


def segmentation_stats(model: torch.nn.Module, loader, device: torch.device, dtype: torch.dtype, amp: bool, binary_threshold: float) -> dict:
    if dataset_num_classes(loader.dataset) == 1:
        return binary_segmentation_stats(model, loader, device, dtype, amp, binary_threshold)

    intersection = torch.zeros(dataset_num_classes(loader.dataset) + 1, dtype=torch.float64)
    union = torch.zeros_like(intersection)
    correct = 0
    total = 0
    model.eval()
    autocast_enabled = amp and device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            images, masks = batch[:2]
            images = images.to(device=device, dtype=dtype, non_blocking=True)
            masks = masks.to(device=device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
                logits = dequantize_model_output(model(images))
            if logits.shape[-2:] != masks.shape[-2:]:
                logits = F.interpolate(logits.float(), size=masks.shape[-2:], mode="bilinear", align_corners=False)
            preds = logits.argmax(dim=1)
            correct += int((preds == masks).sum().item())
            total += masks.numel()
            for class_idx in range(intersection.numel()):
                pred_mask = preds == class_idx
                target_mask = masks == class_idx
                intersection[class_idx] += (pred_mask & target_mask).sum().item()
                union[class_idx] += (pred_mask | target_mask).sum().item()
    valid = union > 0
    iou = torch.zeros_like(intersection)
    iou[valid] = intersection[valid] / union[valid]
    foreground_valid = valid.clone()
    foreground_valid[0] = False
    return {
        "pixel_accuracy": correct / total if total else 0.0,
        "mean_iou": float(iou[valid].mean().item()) if valid.any() else 0.0,
        "foreground_mean_iou": float(iou[foreground_valid].mean().item()) if foreground_valid.any() else 0.0,
        "background_iou": float(iou[0].item()) if valid[0] else 0.0,
        "classes_with_targets": int(foreground_valid.sum().item()),
    }


def maskrcnn_predictions_to_semantic(
    output: dict,
    image_size: tuple[int, int],
    label_map: dict[int, int],
    score_threshold: float,
    mask_threshold: float,
) -> torch.Tensor:
    semantic = torch.zeros(image_size, dtype=torch.long, device=output["scores"].device)
    if output["scores"].numel() == 0:
        return semantic
    keep = output["scores"] >= score_threshold
    if not keep.any():
        return semantic
    for index in torch.argsort(output["scores"][keep]):
        kept_indices = torch.nonzero(keep, as_tuple=False).flatten()
        detection_idx = kept_indices[index]
        class_id = label_map.get(int(output["labels"][detection_idx].item()))
        if class_id is None:
            continue
        mask = output["masks"][detection_idx, 0] >= mask_threshold
        semantic[mask] = class_id
    return semantic


def maskrcnn_segmentation_stats(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    dtype: torch.dtype,
    amp: bool,
    score_threshold: float,
    mask_threshold: float,
) -> dict:
    label_map = coco_label_to_yolo_class()
    num_classes = dataset_num_classes(loader.dataset)
    intersection = torch.zeros(num_classes + 1, dtype=torch.float64)
    union = torch.zeros_like(intersection)
    correct = 0
    total = 0
    detections_kept = 0
    detections_total = 0
    model.eval()
    autocast_enabled = amp and device.type == "cuda"
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device=device, dtype=dtype, non_blocking=True)
            masks = masks.to(device=device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
                outputs = dequantize_model_output(model(images))
            for output, target in zip(outputs, masks):
                detections_total += int(output["scores"].numel())
                detections_kept += int((output["scores"] >= score_threshold).sum().item())
                pred = maskrcnn_predictions_to_semantic(output, target.shape[-2:], label_map, score_threshold, mask_threshold)
                correct += int((pred == target).sum().item())
                total += target.numel()
                for class_idx in range(intersection.numel()):
                    pred_mask = pred == class_idx
                    target_mask = target == class_idx
                    intersection[class_idx] += (pred_mask & target_mask).sum().item()
                    union[class_idx] += (pred_mask | target_mask).sum().item()
    valid = union > 0
    iou = torch.zeros_like(intersection)
    iou[valid] = intersection[valid] / union[valid]
    foreground_valid = valid.clone()
    foreground_valid[0] = False
    return {
        "pixel_accuracy": correct / total if total else 0.0,
        "mean_iou": float(iou[valid].mean().item()) if valid.any() else 0.0,
        "foreground_mean_iou": float(iou[foreground_valid].mean().item()) if foreground_valid.any() else 0.0,
        "background_iou": float(iou[0].item()) if valid[0] else 0.0,
        "classes_with_targets": int(foreground_valid.sum().item()),
        "detections_total": detections_total,
        "detections_kept": detections_kept,
        "detection_score_threshold": score_threshold,
        "detection_mask_threshold": mask_threshold,
    }


def binary_segmentation_stats(model: torch.nn.Module, loader, device: torch.device, dtype: torch.dtype, amp: bool, threshold: float) -> dict:
    tp = fp = fn = tn = 0
    model.eval()
    autocast_enabled = amp and device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            images, masks = batch[:2]
            ignore = batch[2] if len(batch) > 2 else None
            images = images.to(device=device, dtype=dtype, non_blocking=True)
            masks = masks.to(device=device, non_blocking=True).long()
            if ignore is not None:
                ignore = ignore.to(device=device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
                logits = dequantize_model_output(model(images))
            if logits.shape[-2:] != masks.shape[-2:]:
                logits = F.interpolate(logits.float(), size=masks.shape[-2:], mode="bilinear", align_corners=False)
            preds = (logits.sigmoid() > threshold).long()
            if ignore is not None and ignore.any():
                preds = preds.masked_fill(ignore, 0)
                masks = masks.masked_fill(ignore, 0)
            batch_tp, batch_fp, batch_fn, batch_tn = smp.metrics.get_stats(preds, masks, mode="binary")
            tp += int(batch_tp.sum().item())
            fp += int(batch_fp.sum().item())
            fn += int(batch_fn.sum().item())
            tn += int(batch_tn.sum().item())
    union = tp + fp + fn
    total = tp + fp + fn + tn
    return {
        "pixel_accuracy": (tp + tn) / total if total else 0.0,
        "mean_iou": tp / union if union else 0.0,
        "foreground_mean_iou": tp / union if union else 0.0,
        "background_iou": tn / (tn + fp + fn) if (tn + fp + fn) else 0.0,
        "classes_with_targets": 1,
        "true_positive_pixels": tp,
        "false_positive_pixels": fp,
        "false_negative_pixels": fn,
        "true_negative_pixels": tn,
        "binary_threshold": threshold,
    }


def write_result(path: Path, result: dict, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        path.write_text(json.dumps(result, indent=2) + "\n")
        return

    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(result)


def evaluate(args: argparse.Namespace) -> dict:
    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
    os.environ.setdefault("TORCH_HOME", str(DEFAULT_TORCH_HOME))
    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset}")
    calibration_dataset = args.calibration_dataset or args.dataset
    calibration_split = args.calibration_split or args.split
    if not calibration_dataset.exists():
        raise FileNotFoundError(f"Calibration dataset directory not found: {calibration_dataset}")

    device = torch.device(args.device)
    dtype = model_dtype(args)
    model = create_model(args).to(device=device, dtype=dtype)
    model.eval()

    val_loader, num_samples = build_segmentation_loader(args, args.dataset, args.split, args.batch_size, args.mode)
    calibration_batch_size = args.calibration_batch_size or args.batch_size
    calibration_loader, calibration_samples = build_segmentation_loader(args, calibration_dataset, calibration_split, calibration_batch_size, "all")
    print(
        f"segmentation dataset loaded | dataset={args.dataset} | split={args.split} | samples={num_samples} | "
        f"calibration_dataset={calibration_dataset} | calibration_split={calibration_split} | "
        f"calibration_samples={calibration_samples}",
        flush=True,
    )

    profile_batch = next(iter(val_loader))[0][:1].to(device=device, dtype=dtype)
    quant_layers = profile_model(model, profile_batch, device)
    if args.print_quant_layers:
        print_layers(quant_layers)
    if args.save_quant_layers is not None:
        save_layers(quant_layers, args.save_quant_layers)

    exp_dir = resolve_exp_dir(args)
    generated_config_count = 0
    operator_config_count = 0
    if exp_dir is not None:
        config_files, generated_config_count = ensure_experiment_operator_configs(exp_dir, quant_layers, args.model_dtype)
        operator_config_count = len(config_files)
        print(
            f"experiment config loaded | exp_dir={exp_dir} | operator_configs={operator_config_count} | "
            f"generated={generated_config_count}",
            flush=True,
        )
        quant_config = load_experiment_quant_config(exp_dir)
    else:
        quant_config = load_quant_config(args.quant_config)

    replaced_layers = []
    quant_summary = {"qconv_layers": 0, "qlinear_layers": 0, "intpath_qconv_layers": 0, "dequant_qconv_layers": 0}
    quant_backend = "fp"
    if args.quant_backend == "nvidia":
        model, replaced_layers = apply_nvidia_quantization(model)
        model.to(device=device, dtype=dtype)
        calibration_batches = args.calibration_batches if args.calibration_batches is not None else 10
        calibrate_nvidia_model(
            model,
            calibration_loader,
            device,
            dtype,
            calibration_batches,
            lambda batch: batch[0],
        )
        quant_summary = nvidia_quant_summary(model)
        quant_backend = "nvidia_ptq"
        print(
            f"NVIDIA quantization enabled | replaced_layers={len(replaced_layers)} | "
            f"calibration_batches={calibration_batches}",
            flush=True,
        )
    elif quant_config.get("quantization", {}).get("enabled", args.quant_config is not None):
        model, replaced_layers = apply_quantization(model, quant_config, inplace=True)
        model.to(device=device, dtype=dtype)
        quant_summary = quantization_model_summary(model)
        calibration_cfg = quant_config.get("quantization", {}).get("calibration", {}) or {}
        calibration_batches = args.calibration_batches
        if calibration_batches is None:
            calibration_batches = int(calibration_cfg.get("num_batches", 10))
        print(
            f"quantization enabled | replaced_layers={len(replaced_layers)} | "
            f"qconv_layers={quant_summary['qconv_layers']} | intpath_qconv_layers={quant_summary['intpath_qconv_layers']} | "
            f"calibration_batches={calibration_batches}",
            flush=True,
        )
        for layer in replaced_layers:
            print(f"quantized layer {layer['index']}: {layer['type']} {layer['name']}", flush=True)
        calibrate_segmentation_model(model, calibration_loader, device, calibration_batches, dtype)
        quant_backend = "framework_w8a8"

    start = time.monotonic()
    if args.backend == "torchvision-maskrcnn":
        metrics = maskrcnn_segmentation_stats(
            model,
            val_loader,
            device,
            dtype,
            args.amp,
            args.detection_score_threshold,
            args.detection_mask_threshold,
        )
    else:
        metrics = segmentation_stats(model, val_loader, device, dtype, args.amp, args.binary_threshold)
    elapsed = time.monotonic() - start
    checkpoint_path = args.checkpoint or DEFAULT_MASKRCNN_CHECKPOINT if args.backend == "torchvision-maskrcnn" else resolve_checkpoint(
        args.checkpoint,
        args.model or args.arch,
        args.encoder,
        args.encoder_weights,
        args.num_classes,
        args.model_dir,
    )
    model_name = "maskrcnn_resnet50_fpn" if args.backend == "torchvision-maskrcnn" else args.model or args.arch
    return {
        "backend": args.backend,
        "model": model_name,
        "arch": model_name,
        "encoder": args.encoder,
        "encoder_weights": args.encoder_weights,
        "checkpoint": str(checkpoint_path or ""),
        "hub_model": args.hub_model or "",
        "dataset": str(args.dataset),
        "dataset_format": args.dataset_format,
        "calibration_dataset": str(calibration_dataset),
        "split": args.split,
        "calibration_split": calibration_split,
        "mode": args.mode,
        "model_dtype": args.model_dtype,
        "imgsz": args.imgsz,
        "num_classes": args.num_classes,
        "input_normalization": args.input_normalization,
        "mask_mode": args.mask_mode,
        "samples": num_samples,
        "elapsed_sec": elapsed,
        "experiment": str(exp_dir) if exp_dir else "",
        "quant_config": str(args.quant_config) if args.quant_config else "",
        "quant_backend": quant_backend,
        "operator_configs": operator_config_count,
        "generated_operator_configs": generated_config_count,
        "quant_layers": len(replaced_layers),
        **quant_summary,
        **metrics,
        "smp_version": getattr(smp, "__version__", ""),
    }


def main() -> None:
    args = parse_args()
    result = evaluate(args)
    write_result(args.results_file, result, args.results_format)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
