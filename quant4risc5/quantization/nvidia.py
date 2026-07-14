from collections.abc import Callable, Iterable

import torch
from torch import nn

from pytorch_quantization import nn as quant_nn


def tensor_quantizers(model: nn.Module):
    for module in model.modules():
        if isinstance(module, quant_nn.TensorQuantizer):
            yield module


def enable_calibration(model: nn.Module) -> None:
    for module in tensor_quantizers(model):
        if module._calibrator is not None:
            module.disable_quant()
            module.enable_calib()
        else:
            module.disable()


def finish_calibration(model: nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    for module in tensor_quantizers(model):
        if module._calibrator is not None:
            module.load_calib_amax(strict=False)
            module.enable_quant()
            module.disable_calib()
        else:
            module.enable()
    model.to(device=device, dtype=dtype)


def _set_child(root: nn.Module, name: str, child: nn.Module) -> None:
    if not name:
        raise ValueError("NVIDIA quantization requires a container model and cannot replace the root module")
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


def apply_nvidia_quantization(model: nn.Module) -> tuple[nn.Module, list[dict]]:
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


def calibrate_nvidia_model(
    model: nn.Module,
    loader: Iterable,
    device: torch.device,
    dtype: torch.dtype,
    num_batches: int,
    batch_to_input: Callable,
) -> None:
    if num_batches <= 0:
        raise ValueError("num_batches must be greater than zero for NVIDIA PTQ calibration")
    was_training = model.training
    model.eval()
    enable_calibration(model)
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            model(batch_to_input(batch).to(device=device, dtype=dtype, non_blocking=True))
            if batch_idx >= num_batches:
                break
    finish_calibration(model, device, dtype)
    model.train(was_training)


def nvidia_quant_summary(model: nn.Module) -> dict[str, int]:
    quantizers = list(tensor_quantizers(model))
    return {
        "nvidia_quant_conv_layers": sum(isinstance(module, quant_nn.QuantConv2d) for module in model.modules()),
        "nvidia_quant_linear_layers": sum(isinstance(module, quant_nn.QuantLinear) for module in model.modules()),
        "nvidia_tensor_quantizers": len(quantizers),
        "nvidia_calibrated_quantizers": sum(module._calibrator is not None for module in quantizers),
    }
