#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant4risc5.quantization.config import validate_quant_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Migrate quantization YAML files to the AGENTS.md fake-quant schema.")
    parser.add_argument("paths", nargs="+", type=Path, help="YAML file or directory. Directories are scanned recursively.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and report changes without writing files.")
    return parser.parse_args()


def yaml_files(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        if path.is_dir():
            files.extend(path.rglob("*.yaml"))
            files.extend(path.rglob("*.yml"))
        elif path.suffix.lower() in {".yaml", ".yml"}:
            files.append(path)
        else:
            raise ValueError(f"Not a YAML file or directory: {path}")
    return sorted(set(files))


def migrate_operator(op: dict, expected_op_type: str | None = None) -> bool:
    changed = False
    activation = op.setdefault("activation", {})
    source_dtype = str(activation.get("source_dtype", "fp32")).lower()
    low_dtype = source_dtype if source_dtype in {"fp16", "bf16"} else "fp16"

    pre_float_cast = activation.setdefault("pre_float_cast", {})
    desired_precast = {"enabled": True, "dtype": low_dtype, "rounding": "nearest_even"}
    for key, value in desired_precast.items():
        if pre_float_cast.get(key) != value:
            pre_float_cast[key] = value
            changed = True

    activation_quant = activation.setdefault("quant", {})
    for key, value in {"scale_dtype": low_dtype, "zero_point_dtype": "int32"}.items():
        if activation_quant.get(key) != value:
            activation_quant[key] = value
            changed = True

    weight = op.setdefault("weight", {})
    weight_quant = weight.setdefault("quant", {})
    for key, value in {"scale_dtype": low_dtype, "zero_point_dtype": "int32"}.items():
        if weight_quant.get(key) != value:
            weight_quant[key] = value
            changed = True
    if weight.get("prequantized", False) and weight_quant.get("scale") is None:
        weight["prequantized"] = False
        changed = True

    bias = op.setdefault("bias", {})
    if bias.get("dtype") != low_dtype:
        bias["dtype"] = low_dtype
        changed = True

    compute = op.setdefault("compute", {})
    op_type = expected_op_type or op.get("op_type")
    expected_kernel = "conv2d" if op_type == "QConv" else "matmul" if op_type == "QLinear" else None
    if expected_kernel and compute.get("kernel_type") != expected_kernel:
        compute["kernel_type"] = expected_kernel
        changed = True
    legacy_float_cast = compute.pop("float_cast", None)
    if legacy_float_cast is not None:
        changed = True
    float_cast = op.setdefault("float_cast", legacy_float_cast or {})
    for key, value in {
        "enabled": True,
        "input_dtype": "fp32",
        "output_dtype": low_dtype,
        "rounding": "nearest_even",
    }.items():
        if float_cast.get(key) != value:
            float_cast[key] = value
            changed = True

    epilogue = op.setdefault("epilogue", {})
    legacy_requant = op.pop("requant", None)
    if legacy_requant is not None:
        changed = True
    if "requant" not in epilogue:
        epilogue["requant"] = legacy_requant or {"enable": False, "output_dtype": "int8"}
        changed = True

    dequant = op.setdefault("dequant", {})
    if dequant.get("output_dtype") != low_dtype:
        dequant["output_dtype"] = low_dtype
        changed = True

    activation_enabled = bool(activation_quant.get("enabled", True))
    weight_enabled = bool(weight_quant.get("enabled", True))
    desired_compute = (
        {"input_dtype": "int8", "weight_dtype": "int8", "compute_dtype": "integer"}
        if activation_enabled and weight_enabled
        else {"input_dtype": low_dtype, "weight_dtype": low_dtype, "compute_dtype": "floating", "accumulator_dtype": "fp32"}
    )
    for key, value in desired_compute.items():
        if compute.get(key) != value:
            compute[key] = value
            changed = True
    return changed


def migrate_config(data: dict) -> bool:
    changed = False
    quantization = data.get("quantization")
    if isinstance(quantization, dict):
        if "boundary_requant" in quantization:
            quantization.pop("boundary_requant")
            changed = True
        if quantization.get("algorithm") != "hardware_aligned_fake_quant":
            quantization["algorithm"] = "hardware_aligned_fake_quant"
            changed = True

    if isinstance(data.get("defaults"), dict):
        changed = migrate_operator(data["defaults"]) or changed
    if isinstance(data.get("QLinearOp"), dict):
        changed = migrate_operator(data["QLinearOp"], "QLinear") or changed
    if isinstance(data.get("QConvOp"), dict):
        changed = migrate_operator(data["QConvOp"], "QConv") or changed
    for operator in data.get("operators", []) or []:
        changed = migrate_operator(operator, operator.get("op_type")) or changed
    if not any(key in data for key in ("defaults", "QLinearOp", "QConvOp", "operators")):
        changed = migrate_operator(data) or changed
    return changed


def main() -> None:
    args = parse_args()
    files = yaml_files(args.paths)
    changed_count = 0
    for path in files:
        data = yaml.safe_load(path.read_text()) or {}
        changed = migrate_config(data)
        validate_quant_config(data)
        if changed:
            changed_count += 1
            print(f"migrate: {path}")
            if not args.dry_run:
                path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    mode = "dry-run" if args.dry_run else "updated"
    print(f"{mode}: files={len(files)} changed={changed_count}")


if __name__ == "__main__":
    main()
