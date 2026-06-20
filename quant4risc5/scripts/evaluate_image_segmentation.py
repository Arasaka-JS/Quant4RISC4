#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ULTRALYTICS_ROOT = ROOT / "ultralytics"
DEFAULT_DATA = ULTRALYTICS_ROOT / "ultralytics" / "cfg" / "datasets" / "coco8-seg.yaml"
DEFAULT_RESULTS = ROOT / "logs" / "Image_Segmentation" / "eval_results.csv"
DEFAULT_MODEL_DIR = ROOT / "models" / "ultralytics"
DEFAULT_RUNS_DIR = ROOT / "logs" / "Image_Segmentation" / "ultralytics_runs"
DEFAULT_ULTRALYTICS_CONFIG = ROOT / "models" / "ultralytics_config"

os.environ.setdefault("YOLO_CONFIG_DIR", str(DEFAULT_ULTRALYTICS_CONFIG))
os.environ.setdefault("ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS", "1")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ULTRALYTICS_ROOT) not in sys.path:
    sys.path.insert(0, str(ULTRALYTICS_ROOT))

import torch

from ultralytics import YOLO
import ultralytics.data.utils as ultralytics_data_utils
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.torch_utils import select_device

from quant4risc5.quantization import apply_quantization, load_quant_config, profile_model, quantization_model_summary
from quant4risc5.quantization.api import dequantize_model_output, freeze_quantization
from quant4risc5.quantization.profiling import print_layers, save_layers
from quant4risc5.scripts.evaluate_object_detection import (
    _subset_dataset,
    ensure_experiment_operator_configs,
    load_experiment_quant_config,
    model_dtype,
    resolve_exp_dir,
    resolve_model,
    write_result,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a quantized Ultralytics image segmentation model.")
    parser.add_argument("--model", default="yolo26n-seg.pt", help="Local YOLO segmentation .pt path or model name")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory for local YOLO weights")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="YOLO segmentation data YAML")
    parser.add_argument("--calibration-data", type=Path, default=None, help="Optional YOLO data YAML for calibration")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"), help="Dataset split to evaluate")
    parser.add_argument("--calibration-split", default=None, choices=("train", "val", "test"), help="Dataset split to calibrate")
    parser.add_argument("--mode", choices=("100", "all"), default="100", help="Evaluate 100 images or all images")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--calibration-batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--model-dtype", choices=("fp32", "fp16"), default="fp16" if torch.cuda.is_available() else "fp32")
    parser.add_argument("--quant-config", type=Path, default=None, help="Optional YAML quantization config")
    parser.add_argument("--experiment", default=None, help="Experiment name under exp/, e.g. seg")
    parser.add_argument("--exp-root", type=Path, default=ROOT / "exp", help="Root directory containing experiments")
    parser.add_argument("--exp-dir", type=Path, default=None, help="Explicit experiment directory")
    parser.add_argument("--calibration-batches", type=int, default=None, help="Override quant calibration batches")
    parser.add_argument("--print-quant-layers", action="store_true", help="Print Conv/Linear layer names and shapes")
    parser.add_argument("--save-quant-layers", type=Path, default=None, help="Save Conv/Linear layer inventory as JSON")
    parser.add_argument("--results-file", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--results-format", choices=("csv", "json"), default="csv")
    parser.add_argument("--project", type=Path, default=DEFAULT_RUNS_DIR, help="Ultralytics validation output directory")
    parser.add_argument("--name", default="val", help="Ultralytics validation run name")
    parser.add_argument("--conf", type=float, default=None, help="Segmentation confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--save-json", action="store_true", help="Save COCO JSON predictions when supported")
    parser.add_argument("--plots", action="store_true", help="Save validation plots")
    parser.add_argument("--allow-downloads", action="store_true", help="Allow Ultralytics to download missing models/data")
    parser.add_argument("--no-fuse", action="store_true", help="Do not fuse YOLO Conv/BN before quantization")
    return parser.parse_args()


def validation_overrides(args: argparse.Namespace, model: str, data: Path) -> dict:
    return {
        "task": "segment",
        "mode": "val",
        "model": model,
        "data": str(data),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch_size,
        "workers": args.workers,
        "device": args.device,
        "half": args.model_dtype == "fp16",
        "rect": True,
        "save_json": args.save_json,
        "plots": args.plots,
        "project": str(args.project),
        "name": args.name,
        "exist_ok": True,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "verbose": True,
        "compile": False,
        "val": True,
        "save_txt": False,
        "save_conf": False,
    }


def build_segmentation_loader(
    args: argparse.Namespace,
    data_yaml: Path,
    split: str,
    batch_size: int,
    stride: int,
    max_samples: int | None,
):
    if not args.allow_downloads:
        ultralytics_data_utils.check_font = lambda *_, **__: None
    data = check_det_dataset(str(data_yaml), autodownload=args.allow_downloads)
    if not data.get(split):
        raise ValueError(f"Dataset {data_yaml} does not define split '{split}'")
    cfg = get_cfg(
        overrides={
            "task": "segment",
            "mode": "val",
            "data": str(data_yaml),
            "split": split,
            "imgsz": args.imgsz,
            "batch": batch_size,
            "workers": args.workers,
            "rect": True,
            "cache": False,
            "single_cls": False,
            "classes": None,
            "fraction": 1.0,
        }
    )
    dataset = build_yolo_dataset(cfg, data[split], batch_size, data, mode="val", stride=stride)
    dataset = _subset_dataset(dataset, max_samples)
    loader = build_dataloader(dataset, batch_size, args.workers, shuffle=False, rank=-1)
    return loader, data, len(dataset)


def calibrate_segmentation_model(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    num_batches: int,
    dtype: torch.dtype,
) -> None:
    if num_batches <= 0:
        freeze_quantization(model)
        return
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            images = batch["img"].to(device=device, dtype=dtype, non_blocking=True) / 255
            dequantize_model_output(model(images))
            if batch_idx >= num_batches:
                break
    freeze_quantization(model)
    model.train(was_training)


def make_fuse_noop(model: torch.nn.Module) -> None:
    def _fuse_noop(verbose: bool = True):
        return model

    model.fuse = _fuse_noop


def evaluate(args: argparse.Namespace) -> dict:
    model_path = resolve_model(args.model, args.model_dir, args.allow_downloads)
    if not args.data.exists() and not args.allow_downloads:
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")
    calibration_data = args.calibration_data or args.data
    calibration_split = args.calibration_split or args.split
    if not calibration_data.exists() and not args.allow_downloads:
        raise FileNotFoundError(f"Calibration dataset YAML not found: {calibration_data}")

    device = select_device(args.device)
    dtype = model_dtype(args)
    yolo = YOLO(model_path, task="segment")
    model = yolo.model
    if not args.no_fuse and hasattr(model, "fuse"):
        model = model.fuse(verbose=True)
        yolo.model = model
    model.to(device=device, dtype=dtype)
    model.eval()
    make_fuse_noop(model)

    stride = max(int(model.stride.max()), 32) if hasattr(model, "stride") else 32
    max_eval_samples = 100 if args.mode == "100" else None
    val_loader, data, num_samples = build_segmentation_loader(args, args.data, args.split, args.batch_size, stride, max_eval_samples)
    calibration_batch_size = args.calibration_batch_size or args.batch_size
    calibration_loader, _calibration_data, calibration_samples = build_segmentation_loader(
        args,
        calibration_data,
        calibration_split,
        calibration_batch_size,
        stride,
        None,
    )
    print(
        f"segmentation dataset loaded | data={args.data} | split={args.split} | samples={num_samples} | "
        f"calibration_data={calibration_data} | calibration_split={calibration_split} | "
        f"calibration_samples={calibration_samples}",
        flush=True,
    )

    profile_batch = next(iter(val_loader))["img"][:1].to(device=device, dtype=dtype) / 255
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
    if quant_config.get("quantization", {}).get("enabled", args.quant_config is not None):
        model, replaced_layers = apply_quantization(model, quant_config, inplace=True)
        model.to(device=device, dtype=dtype)
        make_fuse_noop(model)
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

    yolo.model = model
    validator_cls = yolo._smart_load("validator")
    val_args = validation_overrides(args, model_path, args.data)
    validator = validator_cls(dataloader=val_loader, args=val_args, _callbacks=yolo.callbacks)
    start = time.monotonic()
    stats = validator(model=model) or {}
    elapsed = time.monotonic() - start
    metrics = validator.metrics
    result = {
        "model": str(args.model),
        "resolved_model": model_path,
        "data": str(args.data),
        "calibration_data": str(calibration_data),
        "split": args.split,
        "calibration_split": calibration_split,
        "mode": args.mode,
        "model_dtype": args.model_dtype,
        "imgsz": args.imgsz,
        "samples": num_samples,
        "elapsed_sec": elapsed,
        "experiment": str(exp_dir) if exp_dir else "",
        "quant_config": str(args.quant_config) if args.quant_config else "",
        "operator_configs": operator_config_count,
        "generated_operator_configs": generated_config_count,
        "quant_layers": len(replaced_layers),
        **quant_summary,
        "ultralytics_version": getattr(sys.modules.get("ultralytics"), "__version__", ""),
    }
    result.update(getattr(metrics, "results_dict", {}) or stats)
    result.update({f"speed/{k}_ms": v for k, v in getattr(metrics, "speed", {}).items()})
    return result


def main() -> None:
    args = parse_args()
    result = evaluate(args)
    write_result(args.results_file, result, args.results_format)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
