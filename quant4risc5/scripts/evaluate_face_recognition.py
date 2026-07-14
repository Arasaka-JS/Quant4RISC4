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
from typing import Callable


ROOT = Path(__file__).resolve().parents[2]
FACENET_ROOT = ROOT / "facenet_pytorch"
DEFAULT_DATASET = ROOT / "datasets" / "lfw"
DEFAULT_RESULTS = ROOT / "logs" / "Face_Recognition" / "eval_results.csv"
DEFAULT_HF_HOME = ROOT / "models" / "hf_home"
DEFAULT_TORCH_HOME = ROOT / "models" / "torch_home"
DEFAULT_EXP_ROOT = ROOT / "exp"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if FACENET_ROOT.exists() and str(FACENET_ROOT) not in sys.path:
    sys.path.insert(0, str(FACENET_ROOT))

import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import Dataset
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import LFWPairs
from torchvision import transforms

from quant4risc5.quantization import apply_quantization, dequantize_model_output, freeze_quantization, load_quant_config, profile_model, quantization_model_summary
from quant4risc5.quantization.nvidia import apply_nvidia_quantization, calibrate_nvidia_model, nvidia_quant_summary
from quant4risc5.quantization.profiling import print_layers, save_layers


MODEL_DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a facenet-pytorch face recognition model on LFW verification.")
    parser.add_argument("--model", default="inception_resnet_v1", choices=("inception_resnet_v1",))
    parser.add_argument("--pretrained", default="vggface2", choices=("vggface2", "casia-webface", "none"))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="LFW dataset root")
    parser.add_argument("--calibration-dataset", type=Path, default=None, help="Optional LFW dataset root for calibration")
    parser.add_argument("--split", default="10fold", choices=("10fold", "train", "test"))
    parser.add_argument("--image-set", default="funneled", choices=("original", "funneled", "deepfunneled"))
    parser.add_argument("--dataset-format", default="torchvision", choices=("torchvision", "kaggle-csv"))
    parser.add_argument("--download", action="store_true", help="Download LFW if missing")
    parser.add_argument("--mode", choices=("100", "all"), default="100", help="Evaluate 100 pairs or all pairs")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--calibration-batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-dtype", choices=tuple(MODEL_DTYPES), default="fp16" if torch.cuda.is_available() else "fp32")
    parser.add_argument("--amp", action="store_true", help="Use torch autocast mixed precision")
    parser.add_argument("--threshold", type=float, default=None, help="Optional fixed Euclidean distance threshold")
    parser.add_argument("--threshold-steps", type=int, default=400)
    parser.add_argument("--quant-config", type=Path, default=None, help="Optional YAML quantization config")
    parser.add_argument("--quant-backend", choices=("framework", "nvidia"), default="framework")
    parser.add_argument("--experiment", default=None, help="Experiment name under exp/, e.g. face")
    parser.add_argument("--exp-root", type=Path, default=DEFAULT_EXP_ROOT)
    parser.add_argument("--exp-dir", type=Path, default=None)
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


def face_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )


class KaggleLfwPairs(Dataset):
    def __init__(self, root: Path, transform: Callable | None = None) -> None:
        self.root = root
        self.transform = transform
        self.image_root = root / "lfw-deepfunneled" / "lfw-deepfunneled"
        self.pairs_file = root / "pairs.csv"
        if not self.image_root.exists():
            raise FileNotFoundError(f"Kaggle LFW image directory not found: {self.image_root}")
        if not self.pairs_file.exists():
            raise FileNotFoundError(f"Kaggle LFW pairs.csv not found: {self.pairs_file}")
        self.samples = self._read_pairs()

    def _image_path(self, name: str, number: str) -> Path:
        return self.image_root / name / f"{name}_{int(number):04d}.jpg"

    def _read_pairs(self) -> list[tuple[Path, Path, int]]:
        samples = []
        with self.pairs_file.open(newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                row = [item.strip() for item in row]
                if len(row) >= 4 and row[3]:
                    name_a, number_a, name_b, number_b = row[:4]
                    samples.append((self._image_path(name_a, number_a), self._image_path(name_b, number_b), 0))
                elif len(row) >= 3:
                    name, number_a, number_b = row[:3]
                    samples.append((self._image_path(name, number_a), self._image_path(name, number_b), 1))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path_a, path_b, target = self.samples[index]
        image_a = Image.open(path_a).convert("RGB")
        image_b = Image.open(path_b).convert("RGB")
        if self.transform is not None:
            image_a = self.transform(image_a)
            image_b = self.transform(image_b)
        return image_a, image_b, target


def build_loader(args: argparse.Namespace, dataset_path: Path | None = None, mode: str | None = None, batch_size: int | None = None) -> tuple[DataLoader, int]:
    dataset_path = dataset_path or args.dataset
    mode = mode or args.mode
    batch_size = batch_size or args.batch_size
    if args.dataset_format == "kaggle-csv":
        dataset = KaggleLfwPairs(dataset_path, transform=face_transform())
    else:
        dataset = LFWPairs(
            root=str(dataset_path),
            split=args.split,
            image_set=args.image_set,
            transform=face_transform(),
            download=args.download,
        )
    if mode == "100":
        dataset = Subset(dataset, list(range(min(100, len(dataset)))))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=args.device.startswith("cuda"),
        num_workers=args.workers,
    )
    return loader, len(dataset)


def create_face_model(args: argparse.Namespace) -> torch.nn.Module:
    try:
        from facenet_pytorch import InceptionResnetV1
    except ImportError as exc:
        raise SystemExit(
            "facenet-pytorch is required. Run scripts/download_face_recognition_assets.py --clone-facenet "
            "or install facenet-pytorch in the active environment."
        ) from exc

    pretrained = None if args.pretrained == "none" else args.pretrained
    return InceptionResnetV1(pretrained=pretrained).eval()


def calibrate_face_model(model: torch.nn.Module, loader: DataLoader, device: torch.device, num_batches: int, dtype: torch.dtype) -> None:
    if num_batches <= 0:
        freeze_quantization(model)
        return
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for batch_idx, (image_a, image_b, _target) in enumerate(loader, start=1):
            images = torch.cat((image_a, image_b), dim=0).to(device=device, dtype=dtype, non_blocking=True)
            dequantize_model_output(model(images))
            if batch_idx >= num_batches:
                break
    freeze_quantization(model)
    model.train(was_training)


def _accuracy_for_threshold(distances: torch.Tensor, labels: torch.Tensor, threshold: float) -> float:
    predictions = distances <= threshold
    return (predictions == labels.bool()).float().mean().item()


def best_threshold(distances: torch.Tensor, labels: torch.Tensor, steps: int) -> tuple[float, float]:
    if distances.numel() == 0:
        return 0.0, 0.0
    if steps <= 1:
        threshold = float(distances.mean().item())
        return threshold, _accuracy_for_threshold(distances, labels, threshold)
    min_distance = float(distances.min().item())
    max_distance = float(distances.max().item())
    thresholds = torch.linspace(min_distance, max_distance, steps=steps)
    best_acc = -1.0
    best_value = min_distance
    for threshold in thresholds:
        threshold_value = float(threshold.item())
        acc = _accuracy_for_threshold(distances, labels, threshold_value)
        if acc > best_acc:
            best_acc = acc
            best_value = threshold_value
    return best_value, best_acc


def verification_metrics(distances: torch.Tensor, labels: torch.Tensor, threshold: float | None, threshold_steps: int) -> dict:
    threshold_value, best_acc = best_threshold(distances, labels, threshold_steps)
    selected_threshold = threshold if threshold is not None else threshold_value
    predictions = distances <= selected_threshold
    same = labels.bool()
    diff = ~same
    correct = predictions == same
    same_count = int(same.sum().item())
    diff_count = int(diff.sum().item())
    return {
        "threshold": selected_threshold,
        "best_threshold": threshold_value,
        "accuracy": correct.float().mean().item() if labels.numel() else 0.0,
        "best_accuracy": best_acc,
        "same_accuracy": correct[same].float().mean().item() if same_count else 0.0,
        "diff_accuracy": correct[diff].float().mean().item() if diff_count else 0.0,
        "same_pairs": same_count,
        "diff_pairs": diff_count,
        "mean_same_distance": distances[same].mean().item() if same_count else 0.0,
        "mean_diff_distance": distances[diff].mean().item() if diff_count else 0.0,
    }


def evaluate(args: argparse.Namespace) -> dict:
    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
    os.environ.setdefault("TORCH_HOME", str(DEFAULT_TORCH_HOME))
    calibration_dataset = args.calibration_dataset or args.dataset

    device = torch.device(args.device)
    dtype = model_dtype(args)
    model = create_face_model(args).to(device=device, dtype=dtype)
    model.eval()

    val_loader, num_samples = build_loader(args)
    calibration_batch_size = args.calibration_batch_size or args.batch_size
    calibration_loader, calibration_samples = build_loader(args, calibration_dataset, "all", calibration_batch_size)
    print(
        f"face dataset loaded | dataset={args.dataset} | split={args.split} | image_set={args.image_set} | "
        f"samples={num_samples} | calibration_dataset={calibration_dataset} | calibration_samples={calibration_samples}",
        flush=True,
    )

    first_batch = next(iter(val_loader))
    profile_batch = first_batch[0][:1].to(device=device, dtype=dtype)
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
            lambda batch: torch.cat((batch[0], batch[1]), dim=0),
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
        calibrate_face_model(model, calibration_loader, device, calibration_batches, dtype)
        quant_backend = "framework_w8a8"

    autocast_enabled = args.amp and device.type == "cuda"
    distances = []
    labels = []
    seen = 0
    start = time.monotonic()
    with torch.no_grad():
        for batch_idx, (image_a, image_b, target) in enumerate(val_loader, start=1):
            image_a = image_a.to(device=device, dtype=dtype, non_blocking=True)
            image_b = image_b.to(device=device, dtype=dtype, non_blocking=True)
            target = target.to(device, non_blocking=True).long()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=autocast_enabled):
                embedding_a = F.normalize(dequantize_model_output(model(image_a)), p=2, dim=1)
                embedding_b = F.normalize(dequantize_model_output(model(image_b)), p=2, dim=1)
                distance = torch.norm(embedding_a - embedding_b, p=2, dim=1)
            distances.append(distance.float().cpu())
            labels.append(target.cpu())
            seen += image_a.shape[0]
            elapsed = time.monotonic() - start
            speed = seen / elapsed if elapsed > 0 else 0.0
            print(f"batch {batch_idx} | seen {seen}/{num_samples} | {speed:.2f} pairs/s", flush=True)

    elapsed = time.monotonic() - start
    all_distances = torch.cat(distances) if distances else torch.empty(0)
    all_labels = torch.cat(labels) if labels else torch.empty(0, dtype=torch.long)
    metrics = verification_metrics(all_distances, all_labels, args.threshold, args.threshold_steps)
    return {
        "task": "face_recognition",
        "model": args.model,
        "pretrained": args.pretrained,
        "dataset": str(args.dataset),
        "calibration_dataset": str(calibration_dataset),
        "split": args.split,
        "image_set": args.image_set,
        "dataset_format": args.dataset_format,
        "mode": args.mode,
        "model_dtype": args.model_dtype,
        "samples": seen,
        "elapsed_sec": elapsed,
        "pairs_per_sec": seen / elapsed if elapsed > 0 else 0.0,
        "experiment": str(exp_dir) if exp_dir else "",
        "quant_config": str(args.quant_config) if args.quant_config else "",
        "quant_backend": quant_backend,
        "operator_configs": operator_config_count,
        "generated_operator_configs": generated_config_count,
        "quant_layers": len(replaced_layers),
        **quant_summary,
        **metrics,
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


def main() -> None:
    args = parse_args()
    result = evaluate(args)
    write_result(args.results_file, result, args.results_format)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
