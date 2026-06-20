#!/usr/bin/env python3
import argparse
import copy
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset


ROOT = Path(__file__).resolve().parents[1]
TIMM_ROOT = ROOT / "pytorch-image-models"
DEFAULT_DATASET = ROOT / "datasets" / "imagenet-1k" / "val"
DEFAULT_CLASS_MAP = ROOT / "datasets" / "imagenet-1k" / "class_map.txt"
DEFAULT_RESULTS = ROOT / "logs" / "Image_Classification" / "pytorch_pt2e_baseline.csv"
DEFAULT_HF_HOME = ROOT / "models" / "hf_home"
DEFAULT_TORCH_HOME = ROOT / "models" / "torch_home"

if str(TIMM_ROOT) not in sys.path:
    sys.path.insert(0, str(TIMM_ROOT))

from timm.data import create_dataset, resolve_data_config
from timm.data.transforms_factory import create_transform
from timm.models import create_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PyTorch official PT2E static int8 quantization as an isolated baseline."
    )
    parser.add_argument("--model", required=True, help="timm model name, e.g. resnet50.tv_in1k")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="ImageFolder validation dataset directory")
    parser.add_argument("--class-map", type=Path, default=DEFAULT_CLASS_MAP, help="Optional ImageNet class map txt file")
    parser.add_argument("--calibration-dataset", type=Path, default=None, help="Optional ImageFolder calibration dataset")
    parser.add_argument("--calibration-class-map", type=Path, default=None, help="Optional calibration class map txt file")
    parser.add_argument("--mode", choices=("100", "all"), default="100", help="Evaluate 100 samples or all samples")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on evaluation samples after mode selection")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--calibration-batch-size", type=int, default=None)
    parser.add_argument("--calibration-batches", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use timm pretrained weights; pass --no-pretrained for offline smoke tests",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional local checkpoint path")
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--compile", action="store_true", help="Compile converted PT2E model with torch.compile")
    parser.add_argument("--cpp-wrapper", action="store_true", help="Use Inductor C++ wrapper when --compile is enabled")
    parser.add_argument("--skip-fp32", action="store_true", help="Only evaluate the PT2E int8 model")
    parser.add_argument("--results-file", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--results-format", choices=("csv", "json"), default="csv")
    return parser.parse_args()


def require_torchao() -> tuple:
    try:
        from torch.export import Dim, export
        from torchao.quantization.pt2e import move_exported_model_to_eval
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
        from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (
            X86InductorQuantizer,
            get_default_x86_inductor_quantization_config,
        )
    except ImportError as exc:
        raise ImportError(
            "PyTorch official PT2E quantization baseline requires torchao. "
            "Install a torchao version compatible with the current PyTorch build."
        ) from exc
    return (
        Dim,
        export,
        move_exported_model_to_eval,
        prepare_pt2e,
        convert_pt2e,
        X86InductorQuantizer,
        get_default_x86_inductor_quantization_config,
    )


def load_model(args: argparse.Namespace) -> torch.nn.Module:
    model = create_model(args.model, pretrained=args.pretrained, num_classes=args.num_classes)
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state.get("state_dict", state), strict=False)
    return model.eval().to(device="cpu", dtype=torch.float32)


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
    if args.max_samples is not None:
        dataset = Subset(dataset, list(range(min(args.max_samples, len(dataset)))))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=args.workers)
    return loader, len(dataset)


def topk_accuracy(output: torch.Tensor, target: torch.Tensor, topk: tuple[int, ...] = (1, 5)) -> list[float]:
    maxk = min(max(topk), output.shape[1])
    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))
    return [correct[: min(k, maxk)].reshape(-1).float().sum().item() * 100.0 / target.numel() for k in topk]


def evaluate_model(model: torch.nn.Module, loader: DataLoader, num_samples: int, label: str) -> dict:
    top1_sum = 0.0
    top5_sum = 0.0
    seen = 0
    start = time.monotonic()
    try:
        model.eval()
    except NotImplementedError:
        pass
    with torch.no_grad():
        for batch_idx, (images, target) in enumerate(loader, start=1):
            images = images.to(device="cpu", dtype=torch.float32)
            target = target.to(device="cpu")
            output = model(images)
            acc1, acc5 = topk_accuracy(output, target)
            batch_size = images.shape[0]
            top1_sum += acc1 * batch_size
            top5_sum += acc5 * batch_size
            seen += batch_size
            elapsed = time.monotonic() - start
            speed = seen / elapsed if elapsed > 0 else 0.0
            print(
                f"{label} batch {batch_idx} | seen {seen}/{num_samples} | "
                f"top1 {top1_sum / seen:.3f} | top5 {top5_sum / seen:.3f} | {speed:.2f} img/s",
                flush=True,
            )
    elapsed = time.monotonic() - start
    return {
        f"{label}_top1": top1_sum / seen if seen else 0.0,
        f"{label}_top5": top5_sum / seen if seen else 0.0,
        f"{label}_elapsed_sec": elapsed,
        f"{label}_img_per_sec": seen / elapsed if elapsed > 0 else 0.0,
    }


def calibrate(model: torch.nn.Module, loader: DataLoader, num_batches: int) -> None:
    try:
        model.eval()
    except NotImplementedError:
        pass
    with torch.no_grad():
        for batch_idx, (images, _target) in enumerate(loader, start=1):
            model(images.to(device="cpu", dtype=torch.float32))
            if batch_idx >= num_batches:
                break


def build_pt2e_quantized_model(args: argparse.Namespace, float_model: torch.nn.Module, calibration_loader: DataLoader) -> torch.nn.Module:
    Dim, export, move_exported_model_to_eval, prepare_pt2e, convert_pt2e, X86InductorQuantizer, get_default_config = require_torchao()
    example_inputs = (next(iter(calibration_loader))[0].to(device="cpu", dtype=torch.float32),)
    dynamic_shapes = ({0: Dim("batch", min=1, max=max(args.batch_size, args.calibration_batch_size or args.batch_size))},)

    exported_model = export(copy.deepcopy(float_model), example_inputs, dynamic_shapes=dynamic_shapes).module()
    move_exported_model_to_eval(exported_model)
    quantizer = X86InductorQuantizer()
    quantizer.set_global(get_default_config())
    prepared_model = prepare_pt2e(exported_model, quantizer)
    move_exported_model_to_eval(prepared_model)
    calibrate(prepared_model, calibration_loader, args.calibration_batches)
    converted_model = convert_pt2e(prepared_model)
    move_exported_model_to_eval(converted_model)

    if args.compile:
        if args.cpp_wrapper:
            import torch._inductor.config as inductor_config

            inductor_config.cpp_wrapper = True
        converted_model = torch.compile(converted_model)
    return converted_model


def evaluate(args: argparse.Namespace) -> dict:
    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
    os.environ.setdefault("TORCH_HOME", str(DEFAULT_TORCH_HOME))
    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset}")
    if args.calibration_dataset is not None and not args.calibration_dataset.exists():
        raise FileNotFoundError(f"Calibration dataset directory not found: {args.calibration_dataset}")

    float_model = load_model(args)
    eval_loader, num_samples = build_loader(args, float_model)
    calibration_loader = eval_loader
    if args.calibration_dataset is not None:
        calibration_loader, _calibration_samples = build_loader(
            args,
            float_model,
            dataset_path=args.calibration_dataset,
            class_map=args.calibration_class_map,
            use_default_class_map=False,
            mode="all",
            batch_size=args.calibration_batch_size or args.batch_size,
        )

    fp32_metrics = {} if args.skip_fp32 else evaluate_model(float_model, eval_loader, num_samples, "fp32")
    pt2e_model = build_pt2e_quantized_model(args, float_model, calibration_loader)
    pt2e_metrics = evaluate_model(pt2e_model, eval_loader, num_samples, "pt2e_int8")

    result = {
        "model": args.model,
        "dataset": str(args.dataset),
        "calibration_dataset": str(args.calibration_dataset) if args.calibration_dataset else "",
        "mode": args.mode,
        "samples": num_samples,
        "max_samples": args.max_samples or "",
        "batch_size": args.batch_size,
        "calibration_batches": args.calibration_batches,
        "backend": "pytorch_pt2e_x86_inductor",
        **fp32_metrics,
        **pt2e_metrics,
    }
    if not args.skip_fp32:
        result["top1_delta_pt2e_minus_fp32"] = result["pt2e_int8_top1"] - result["fp32_top1"]
        result["top5_delta_pt2e_minus_fp32"] = result["pt2e_int8_top5"] - result["fp32_top5"]
    return result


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
