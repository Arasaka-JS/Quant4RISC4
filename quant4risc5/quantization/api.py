import copy
import re
from pathlib import Path
from typing import Iterable

import torch
import yaml
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from .modules import QConv2d, QLinear
from .modules import QTensor, dequantize_qtensor, freeze_qtensor_boundaries, quantize_qtensor_boundary, reset_qtensor_boundaries, set_qtensor_boundary_requant
from .profiling import profile_model


_QTENSOR_PATCHED = False


def _patch_qtensor_module_call() -> None:
    global _QTENSOR_PATCHED
    if _QTENSOR_PATCHED:
        return
    original_call_impl = nn.Module._call_impl

    def _first_qtensor(value):
        if isinstance(value, QTensor):
            return value
        if isinstance(value, (tuple, list)):
            for item in value:
                found = _first_qtensor(item)
                if found is not None:
                    return found
        if isinstance(value, dict):
            for item in value.values():
                found = _first_qtensor(item)
                if found is not None:
                    return found
        return None

    def _requantize_boundary(value, key: tuple):
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return quantize_qtensor_boundary(key, value)
        if isinstance(value, tuple):
            return tuple(_requantize_boundary(item, key) for item in value)
        if isinstance(value, list):
            return [_requantize_boundary(item, key) for item in value]
        if isinstance(value, dict):
            return {name: _requantize_boundary(item, key) for name, item in value.items()}
        return value

    def _call_impl_with_qtensor(self, *args, **kwargs):
        reference = None
        boundary_modules = ()
        should_boundary_quantize = isinstance(self, boundary_modules)
        if not isinstance(self, (QConv2d, QLinear)):
            reference = _first_qtensor(args) or _first_qtensor(kwargs)
            args = dequantize_qtensor(args)
            kwargs = dequantize_qtensor(kwargs)
        result = original_call_impl(self, *args, **kwargs)
        if reference is not None and should_boundary_quantize:
            result = _requantize_boundary(result, ("module", id(self)))
        return result

    nn.Module._call_impl = _call_impl_with_qtensor
    _QTENSOR_PATCHED = True


def load_quant_config(path: Path | str | None) -> dict:
    if path is None:
        return {}
    with Path(path).open("r") as f:
        return yaml.safe_load(f) or {}


def _defaults(config: dict) -> dict:
    return config.get("defaults") or config.get("QLinearOp") or config.get("QConvOp") or {}


def _single_operator_config(config: dict) -> dict:
    return config.get("QLinearOp") or config.get("QConvOp") or {}


def _operator_configs(config: dict) -> dict[str, dict]:
    operators = config.get("operators") or []
    single_operator = _single_operator_config(config)
    if not operators and single_operator.get("name"):
        operators = [single_operator]
    return {op["name"]: op for op in operators if op.get("name")}


def _stage_number(stage: str) -> int | None:
    match = re.fullmatch(r"(?:layer|lay)(\d+)", stage, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def _stage_selected(stage: str, selection: dict) -> bool:
    stages = selection.get("stages", {}) or {}
    names = stages.get("names") or []
    if names and stage in names:
        return True

    range_value = stages.get("range")
    if range_value and len(range_value) == 2:
        current = _stage_number(stage)
        start = _stage_number(str(range_value[0]))
        end = _stage_number(str(range_value[1]))
        if current is not None and start is not None and end is not None:
            return min(start, end) <= current <= max(start, end)

    return False


def _name_parts(name: str) -> dict:
    parts = name.split(".")
    info = {"stage": parts[0] if parts else "", "block": None, "op": parts[-1] if parts else ""}
    if len(parts) >= 3 and parts[1].isdigit():
        info["block"] = int(parts[1])
    return info


def _value_matches(value, allowed) -> bool:
    if allowed is None:
        return True
    return str(value) in {str(item) for item in allowed}


def _range_matches(value: int | None, range_value) -> bool:
    if range_value is None:
        return True
    if value is None or len(range_value) != 2:
        return False
    start, end = int(range_value[0]), int(range_value[1])
    return min(start, end) <= value <= max(start, end)


def _pattern_matches(name: str, module: nn.Module, pattern: dict) -> bool:
    parts = _name_parts(name)
    module_type = module.__class__.__name__
    if not _value_matches(module_type, pattern.get("types")):
        return False
    if not _value_matches(parts["stage"], pattern.get("stages")):
        return False
    if not _value_matches(parts["op"], pattern.get("convs") or pattern.get("ops")):
        return False
    if not _value_matches(parts["block"], pattern.get("blocks")):
        return False
    if not _range_matches(parts["block"], pattern.get("block_range")):
        return False
    return True


def _matches(name: str, module: nn.Module, index: int, selection: dict) -> bool:
    include = selection.get("include") or []
    exclude = selection.get("exclude") or []
    types = selection.get("types") or ["Conv2d", "Linear"]
    indices = set(selection.get("indices") or [])
    patterns = selection.get("patterns") or []
    stage = name.split(".", 1)[0] if name else ""
    module_type = module.__class__.__name__

    if module_type not in types:
        return False

    selected = not include and not indices and not patterns and not (selection.get("stages") or {})
    selected = selected or any(re.search(pattern, name) for pattern in include)
    selected = selected or index in indices
    selected = selected or _stage_selected(stage, selection)
    selected = selected or any(_pattern_matches(name, module, pattern) for pattern in patterns)
    if any(re.search(pattern, name) for pattern in exclude):
        return False
    return selected


def _set_child(root: nn.Module, name: str, child: nn.Module) -> None:
    if not name:
        raise ValueError("apply_quantization requires a container model and cannot replace the root module")
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent._modules[part]
    parent._modules[parts[-1]] = child


def _fuse_adjacent_conv_bn(module: nn.Module) -> None:
    children = list(module.named_children())
    for _, child in children:
        _fuse_adjacent_conv_bn(child)

    for (conv_name, conv), (bn_name, bn) in zip(children, children[1:]):
        if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
            if conv.training or bn.training:
                raise ValueError("Conv-BN fusion requires eval mode before quantization")
            module._modules[conv_name] = fuse_conv_bn_eval(conv, bn)
            module._modules[bn_name] = nn.Identity()


def _validate_operator_type(name: str, module: nn.Module, layer_config: dict) -> None:
    op_type = str(layer_config.get("op_type", "")).lower()
    if not op_type:
        return
    expected = "qconv" if isinstance(module, nn.Conv2d) else "qlinear"
    if op_type.lower() != expected:
        raise ValueError(f"Operator config for {name} has op_type={layer_config.get('op_type')}, expected {expected}")


def apply_quantization(model: nn.Module, config: dict, inplace: bool = True) -> tuple[nn.Module, list[dict]]:
    _patch_qtensor_module_call()
    reset_qtensor_boundaries()
    set_qtensor_boundary_requant(bool(config.get("quantization", {}).get("boundary_requant", True)))
    if not inplace:
        model = copy.deepcopy(model)
    _fuse_adjacent_conv_bn(model)

    selection = config.get("layer_selection", {}) or {}
    defaults = _defaults(config)
    per_operator = _operator_configs(config)
    replaced = []
    quant_index = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, (QConv2d, QLinear)):
            continue
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            quant_index += 1
            layer_config = per_operator.get(name, defaults)
            if per_operator and name not in per_operator:
                continue
            if not per_operator and not _matches(name, module, quant_index, selection):
                continue
            _validate_operator_type(name, module, layer_config)
            if isinstance(module, nn.Conv2d):
                new_module = QConv2d(module, layer_config)
            else:
                new_module = QLinear(module, layer_config)
            _set_child(model, name, new_module)
            replaced.append({"index": quant_index, "name": name, "type": module.__class__.__name__})
    return model, replaced


def freeze_quantization(model: nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "freeze_quant"):
            module.freeze_quant()
    freeze_qtensor_boundaries()


def dequantize_model_output(output):
    return dequantize_qtensor(output)


def quantization_model_summary(model: nn.Module) -> dict[str, int]:
    qconv_layers = [module for module in model.modules() if isinstance(module, QConv2d)]
    qlinear_layers = [module for module in model.modules() if isinstance(module, QLinear)]
    intpath_qconv_layers = [
        module
        for module in qconv_layers
        if module.activation_enabled and module.weight_enabled and not module.dequant_enabled
    ]
    intpath_qlinear_layers = [
        module
        for module in qlinear_layers
        if module.activation_enabled and module.weight_enabled and not module.dequant_enabled
    ]
    w8a16_layers = [
        module
        for module in [*qconv_layers, *qlinear_layers]
        if not module.activation_enabled and module.weight_enabled
    ]
    return {
        "qconv_layers": len(qconv_layers),
        "qlinear_layers": len(qlinear_layers),
        "intpath_qconv_layers": len(intpath_qconv_layers),
        "dequant_qconv_layers": len(qconv_layers) - len(intpath_qconv_layers),
        "intpath_qlinear_layers": len(intpath_qlinear_layers),
        "dequant_qlinear_layers": len(qlinear_layers) - len(intpath_qlinear_layers),
        "w8a16_layers": len(w8a16_layers),
    }


def calibrate_model(
    model: nn.Module,
    loader: Iterable,
    device: torch.device,
    num_batches: int,
    input_dtype: torch.dtype | None = None,
) -> None:
    if num_batches <= 0:
        raise ValueError("num_batches must be greater than zero for static quantization calibration")
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for batch_idx, (images, _target) in enumerate(loader, start=1):
            images = images.to(device=device, dtype=input_dtype, non_blocking=True) if input_dtype else images.to(device, non_blocking=True)
            dequantize_model_output(model(images))
            if batch_idx >= num_batches:
                break
    freeze_quantization(model)
    model.train(was_training)
