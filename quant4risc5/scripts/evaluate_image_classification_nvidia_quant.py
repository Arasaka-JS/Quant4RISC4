#!/usr/bin/env python3
import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch import nn

from pytorch_quantization import nn as quant_nn

import evaluate_image_classification as image_eval


DEFAULT_RESULTS = image_eval.ROOT / "logs" / "Image_Classification" / "nvidia_quant_eval_results.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a timm classifier with NVIDIA pytorch-quantization PTQ.")
    parser.add_argument("--model", required=True, help="timm model name, e.g. resnet50.tv_in1k")
    parser.add_argument("--dataset", type=Path, default=image_eval.DEFAULT_DATASET)
    parser.add_argument("--class-map", type=Path, default=image_eval.DEFAULT_CLASS_MAP)
    parser.add_argument("--calibration-dataset", type=Path, default=None)
    parser.add_argument("--calibration-class-map", type=Path, default=None)
    parser.add_argument("--mode", choices=("100", "all"), default="100")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--calibration-batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-dtype", choices=tuple(image_eval.MODEL_DTYPES), default="fp32")
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--calibration-batches", type=int, default=10)
    parser.add_argument("--results-file", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--results-format", choices=("csv", "json"), default="json")
    return parser.parse_args()


def _tensor_quantizers(model: torch.nn.Module):
    for module in model.modules():
        if isinstance(module, quant_nn.TensorQuantizer):
            yield module


def enable_calibration(model: torch.nn.Module) -> None:
    for module in _tensor_quantizers(model):
        if module._calibrator is not None:
            module.disable_quant()
            module.enable_calib()
        else:
            module.disable()


def finish_calibration(model: torch.nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    for module in _tensor_quantizers(model):
        if module._calibrator is not None:
            module.load_calib_amax()
            module.enable_quant()
            module.disable_calib()
        else:
            module.enable()
    model.to(device=device, dtype=dtype)


def _set_child(root: torch.nn.Module, name: str, child: torch.nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent._modules[part]
    parent._modules[parts[-1]] = child


def _copy_conv2d(conv: nn.Conv2d) -> quant_nn.QuantConv2d:
    quant_conv = quant_nn.QuantConv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        conv.dilation,
        conv.groups,
        conv.bias is not None,
        conv.padding_mode,
    )
    quant_conv.weight.data.copy_(conv.weight.data)
    if conv.bias is not None:
        quant_conv.bias.data.copy_(conv.bias.data)
    return quant_conv


def _copy_linear(linear: nn.Linear) -> quant_nn.QuantLinear:
    quant_linear = quant_nn.QuantLinear(linear.in_features, linear.out_features, linear.bias is not None)
    quant_linear.weight.data.copy_(linear.weight.data)
    if linear.bias is not None:
        quant_linear.bias.data.copy_(linear.bias.data)
    return quant_linear


def apply_nvidia_quantization(model: torch.nn.Module) -> tuple[torch.nn.Module, list[dict]]:
    replaced = []
    quant_index = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, (quant_nn.QuantConv2d, quant_nn.QuantLinear)):
            continue
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            quant_index += 1
            new_module = _copy_conv2d(module) if isinstance(module, nn.Conv2d) else _copy_linear(module)
            _set_child(model, name, new_module)
            replaced.append({"index": quant_index, "name": name, "type": module.__class__.__name__})
    return model, replaced


def calibrate_model(model: torch.nn.Module, loader, device: torch.device, dtype: torch.dtype, num_batches: int) -> None:
    if num_batches <= 0:
        return
    was_training = model.training
    model.eval()
    enable_calibration(model)
    with torch.no_grad():
        for batch_idx, (images, _target) in enumerate(loader, start=1):
            images = images.to(device=device, dtype=dtype, non_blocking=True)
            model(images)
            if batch_idx >= num_batches:
                break
    finish_calibration(model, device, dtype)
    model.train(was_training)


def quant_summary(model: torch.nn.Module) -> dict[str, int]:
    quantizers = list(_tensor_quantizers(model))
    return {
        "nvidia_quant_conv_layers": sum(isinstance(module, quant_nn.QuantConv2d) for module in model.modules()),
        "nvidia_quant_linear_layers": sum(isinstance(module, quant_nn.QuantLinear) for module in model.modules()),
        "nvidia_tensor_quantizers": len(quantizers),
        "nvidia_calibrated_quantizers": sum(module._calibrator is not None for module in quantizers),
    }


def evaluate(args: argparse.Namespace) -> dict:
    os.environ.setdefault("HF_HOME", str(image_eval.DEFAULT_HF_HOME))
    os.environ.setdefault("TORCH_HOME", str(image_eval.DEFAULT_TORCH_HOME))
    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset}")
    if args.calibration_dataset is not None and not args.calibration_dataset.exists():
        raise FileNotFoundError(f"Calibration dataset directory not found: {args.calibration_dataset}")

    device = torch.device(args.device)
    dtype = image_eval.model_dtype(args)
    model = image_eval.create_model(args.model, pretrained=args.pretrained, num_classes=args.num_classes)
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state.get("state_dict", state), strict=False)
    model.to(device=device, dtype=dtype)
    model.eval()
    model, replaced_layers = apply_nvidia_quantization(model)
    model.to(device=device, dtype=dtype)
    model.eval()

    loader, num_samples = image_eval.build_loader(args, model)
    calibration_loader = loader
    calibration_samples = num_samples
    if args.calibration_dataset is not None:
        calibration_batch_size = args.calibration_batch_size or args.batch_size
        calibration_loader, calibration_samples = image_eval.build_loader(
            args,
            model,
            dataset_path=args.calibration_dataset,
            class_map=args.calibration_class_map,
            use_default_class_map=False,
            mode="all",
            batch_size=calibration_batch_size,
        )
    print(
        f"nvidia quantization enabled | model={args.model} | calibration_batches={args.calibration_batches} | "
        f"calibration_samples={calibration_samples} | replaced_layers={len(replaced_layers)}",
        flush=True,
    )
    for layer in replaced_layers:
        print(f"nvidia quantized layer {layer['index']}: {layer['type']} {layer['name']}", flush=True)
    calibrate_model(model, calibration_loader, device, dtype, args.calibration_batches)
    summary = quant_summary(model)
    print(json.dumps(summary, indent=2), flush=True)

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
                output = model(images)
            acc1, acc5 = image_eval.accuracy(output, target, topk=(1, 5))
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
        "quant_backend": "nvidia_pytorch_quantization",
        "model": args.model,
        "dataset": str(args.dataset),
        "calibration_dataset": str(args.calibration_dataset) if args.calibration_dataset else "",
        "mode": args.mode,
        "model_dtype": args.model_dtype,
        "calibration_batches": args.calibration_batches,
        "quant_layers": len(replaced_layers),
        "samples": seen,
        "top1": top1_sum / seen if seen else 0.0,
        "top5": top5_sum / seen if seen else 0.0,
        "elapsed_sec": elapsed,
        "img_per_sec": seen / elapsed if elapsed > 0 else 0.0,
        **summary,
    }


def main() -> None:
    args = parse_args()
    result = evaluate(args)
    image_eval.write_result(args.results_file, result, args.results_format)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
