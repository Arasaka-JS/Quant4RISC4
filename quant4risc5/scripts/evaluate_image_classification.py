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
TIMM_ROOT = ROOT / "pytorch-image-models"
DEFAULT_DATASET = ROOT / "datasets" / "imagenet-1k" / "val"
DEFAULT_CLASS_MAP = ROOT / "datasets" / "imagenet-1k" / "class_map.txt"
DEFAULT_RESULTS = ROOT / "logs" / "Image_Classification" / "eval_results.csv"
DEFAULT_HF_HOME = ROOT / "models" / "hf_home"
DEFAULT_TORCH_HOME = ROOT / "models" / "torch_home"
DEFAULT_EXP_ROOT = ROOT / "exp"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TIMM_ROOT) not in sys.path:
    sys.path.insert(0, str(TIMM_ROOT))

import torch
import yaml
from torch.utils.data import DataLoader, Subset

MODEL_DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

from timm.data import create_dataset, resolve_data_config
from timm.data.transforms_factory import create_transform
from timm.models import create_model
from timm.utils import accuracy

from quant4risc5.quantization import apply_quantization, calibrate_model, dequantize_model_output, load_quant_config, profile_model, quantization_model_summary
from quant4risc5.quantization.profiling import print_layers, save_layers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a timm image classification model.")
    parser.add_argument("--model", required=True, help="timm model name, e.g. resnet50.tv_in1k")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="ImageFolder dataset directory")
    parser.add_argument("--class-map", type=Path, default=DEFAULT_CLASS_MAP, help="Optional class map txt file")
    parser.add_argument("--calibration-dataset", type=Path, default=None, help="Optional ImageFolder dataset for calibration")
    parser.add_argument("--calibration-class-map", type=Path, default=None, help="Optional class map for calibration dataset")
    parser.add_argument("--mode", choices=("100", "all"), default="100", help="Evaluate 100 samples or all samples")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--calibration-batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-dtype", choices=tuple(MODEL_DTYPES), default="fp16", help="Model and input dtype")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use timm pretrained weights")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional local checkpoint path")
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--amp", action="store_true", help="Use torch autocast mixed precision")
    parser.add_argument("--quant-config", type=Path, default=None, help="Optional YAML quantization config")
    parser.add_argument("--experiment", default=None, help="Experiment name under exp/, e.g. test0601")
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
    op = copy.deepcopy(_template_op(template, layer["type"]))
    op["op_type"] = "QLinear" if is_linear else "QConv"
    op["name"] = layer["name"]
    op["role"] = layer["name"].split(".")[-1]
    op.setdefault("bias", {})["enabled"] = bool(layer.get("bias", False))
    op.setdefault("compute", {})["kernel_type"] = "matmul" if is_linear else "conv2d"
    return {"QLinearOp" if is_linear else "QConvOp": op}


def ensure_experiment_operator_configs(exp_dir: Path, quant_layers: list[dict]) -> tuple[list[Path], int]:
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
        data = _layer_to_operator_config(template, layer)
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
            "algorithm": "hardware_aligned_fake_quant",
            "calibration": {"enabled": True, "num_batches": 10},
        },
        "layer_selection": {"types": ["Conv2d", "Linear"]},
        "operators": operators,
    }


def build_loader(
    args: argparse.Namespace,
    model: torch.nn.Module,
    dataset_path: Path | None = None,
    class_map: Path | None = None,
    use_default_class_map: bool = True,
    mode: str | None = None,
    batch_size: int | None = None,
) -> tuple[DataLoader, int]:
    dataset_path = dataset_path or args.dataset
    class_map = class_map if class_map is not None or not use_default_class_map else args.class_map
    mode = mode or args.mode
    batch_size = batch_size or args.batch_size
    data_config = resolve_data_config(vars(args), model=model, verbose=True)
    dataset = create_dataset(
        name="",
        root=str(dataset_path),
        split="validation",
        class_map=str(class_map) if class_map and class_map.exists() else None,
        is_training=False,
    )
    dataset.transform = create_transform(
        data_config["input_size"],
        is_training=False,
        interpolation=data_config["interpolation"],
        mean=data_config["mean"],
        std=data_config["std"],
        crop_pct=data_config["crop_pct"],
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


def evaluate(args: argparse.Namespace) -> dict:
    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
    os.environ.setdefault("TORCH_HOME", str(DEFAULT_TORCH_HOME))

    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset}")
    if args.calibration_dataset is not None and not args.calibration_dataset.exists():
        raise FileNotFoundError(f"Calibration dataset directory not found: {args.calibration_dataset}")

    device = torch.device(args.device)
    dtype = model_dtype(args)
    model = create_model(args.model, pretrained=args.pretrained, num_classes=args.num_classes)
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state.get("state_dict", state), strict=False)
    model.to(device=device, dtype=dtype)
    model.eval()

    loader, num_samples = build_loader(args, model)
    calibration_loader = loader
    if args.calibration_dataset is not None:
        calibration_batch_size = args.calibration_batch_size or args.batch_size
        calibration_loader, calibration_samples = build_loader(
            args,
            model,
            dataset_path=args.calibration_dataset,
            class_map=args.calibration_class_map,
            use_default_class_map=False,
            mode="all",
            batch_size=calibration_batch_size,
        )
        print(
            f"calibration dataset loaded | dataset={args.calibration_dataset} | samples={calibration_samples} | "
            f"batch_size={calibration_batch_size}",
            flush=True,
        )
    profile_batch = next(iter(loader))[0][:1].to(dtype=dtype)
    quant_layers = profile_model(model, profile_batch, device)
    if args.print_quant_layers:
        print_layers(quant_layers)
    if args.save_quant_layers is not None:
        save_layers(quant_layers, args.save_quant_layers)

    exp_dir = resolve_exp_dir(args)
    generated_config_count = 0
    operator_config_count = 0
    if exp_dir is not None:
        config_files, generated_config_count = ensure_experiment_operator_configs(exp_dir, quant_layers)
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
    quant_summary = {"qconv_layers": 0, "qlinear_layers": 0}
    if quant_config.get("quantization", {}).get("enabled", args.quant_config is not None):
        model, replaced_layers = apply_quantization(model, quant_config, inplace=True)
        model.to(device=device, dtype=dtype)
        quant_summary = quantization_model_summary(model)
        calibration_cfg = quant_config.get("quantization", {}).get("calibration", {}) or {}
        calibration_batches = args.calibration_batches
        if calibration_batches is None:
            calibration_batches = int(calibration_cfg.get("num_batches", 10))
        print(f"quantization enabled | replaced_layers={len(replaced_layers)} | calibration_batches={calibration_batches}", flush=True)
        for layer in replaced_layers:
            print(f"quantized layer {layer['index']}: {layer['type']} {layer['name']}", flush=True)
        calibrate_model(model, calibration_loader, device, calibration_batches, input_dtype=dtype)

    autocast_enabled = args.amp and device.type == "cuda"

    top1_sum = 0.0
    top5_sum = 0.0
    seen = 0
    start = time.monotonic()

    with torch.no_grad():
        for batch_idx, (images, target) in enumerate(loader, start=1):
            images = images.to(device=device, dtype=dtype, non_blocking=True)
            target = target.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=autocast_enabled):
                output = dequantize_model_output(model(images))

            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            batch_size = images.shape[0]
            top1_sum += acc1.item() * batch_size
            top5_sum += acc5.item() * batch_size
            seen += batch_size

            elapsed = time.monotonic() - start
            speed = seen / elapsed if elapsed > 0 else 0.0
            print(
                f"batch {batch_idx} | seen {seen}/{num_samples} | "
                f"top1 {top1_sum / seen:.3f} | top5 {top5_sum / seen:.3f} | {speed:.2f} img/s",
                flush=True,
            )

    elapsed = time.monotonic() - start
    return {
        "model": args.model,
        "dataset": str(args.dataset),
        "calibration_dataset": str(args.calibration_dataset) if args.calibration_dataset else "",
        "mode": args.mode,
        "model_dtype": args.model_dtype,
        "samples": seen,
        "top1": top1_sum / seen if seen else 0.0,
        "top5": top5_sum / seen if seen else 0.0,
        "elapsed_sec": elapsed,
        "img_per_sec": seen / elapsed if elapsed > 0 else 0.0,
        "experiment": str(exp_dir) if exp_dir else "",
        "quant_config": str(args.quant_config) if args.quant_config else "",
        "operator_configs": operator_config_count,
        "generated_operator_configs": generated_config_count,
        "quant_layers": len(replaced_layers),
        **quant_summary,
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
