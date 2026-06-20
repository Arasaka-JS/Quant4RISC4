import json
from pathlib import Path

import torch
from torch import nn


def profile_model(model: nn.Module, sample: torch.Tensor, device: torch.device) -> list[dict]:
    layers: list[dict] = []
    hooks = []
    quant_types = (nn.Conv2d, nn.Linear)

    for name, module in model.named_modules():
        if isinstance(module, quant_types):
            record = {
                "index": len(layers) + 1,
                "name": name,
                "stage": name.split(".", 1)[0] if name else "",
                "type": module.__class__.__name__,
                "weight_shape": tuple(module.weight.shape),
                "bias": module.bias is not None,
            }
            layers.append(record)

            def make_hook(rec: dict):
                def hook(_module, inputs, output):
                    rec["input_shape"] = tuple(inputs[0].shape) if inputs else None
                    rec["output_shape"] = tuple(output.shape) if hasattr(output, "shape") else None

                return hook

            hooks.append(module.register_forward_hook(make_hook(record)))

    with torch.no_grad():
        model(sample.to(device))

    for hook in hooks:
        hook.remove()
    return layers


def print_layers(layers: list[dict]) -> None:
    print("index\ttype\tstage\tname\tinput_shape\toutput_shape\tweight_shape\tbias", flush=True)
    for layer in layers:
        print(
            f"{layer['index']}\t{layer['type']}\t{layer['stage']}\t{layer['name']}\t"
            f"{layer.get('input_shape')}\t{layer.get('output_shape')}\t{layer['weight_shape']}\t{layer['bias']}",
            flush=True,
        )


def save_layers(layers: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(layers, indent=2) + "\n")
