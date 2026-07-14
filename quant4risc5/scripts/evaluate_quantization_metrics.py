#!/usr/bin/env python3
import argparse
import copy
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant4risc5.quantization import apply_quantization, calibrate_model, dequantize_model_output, load_quant_config
from quant4risc5.quantization.modules import QTensor
from quant4risc5.quantization.nvidia import apply_nvidia_quantization, calibrate_nvidia_model, nvidia_quant_summary


DEFAULT_OUTPUT = ROOT / "logs" / "Quantization_Metrics" / "qlinear_v1_l1_l2.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate QLinear L1 operator and L2 layer metrics.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20260713)
    return parser.parse_args()


def tensor_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    reference = reference.detach().float().reshape(-1)
    candidate = candidate.detach().float().reshape(-1)
    error = reference - candidate
    signal_power = reference.square().mean()
    noise_power = error.square().mean()
    cosine = F.cosine_similarity(reference.unsqueeze(0), candidate.unsqueeze(0), dim=1).item()
    sqnr = None if noise_power == 0 else 10.0 * math.log10((signal_power / noise_power).item())
    return {
        "mse": noise_power.item(),
        "cosine_similarity": cosine,
        "sqnr_db": sqnr,
        "max_abs_error": error.abs().max().item(),
    }


def kl_metric(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    reference_prob = F.softmax(reference.detach().float(), dim=-1)
    candidate_log_prob = F.log_softmax(candidate.detach().float(), dim=-1)
    return F.kl_div(candidate_log_prob, reference_prob, reduction="batchmean").item()


def calibration_loader(x: torch.Tensor) -> DataLoader:
    return DataLoader(TensorDataset(x, torch.zeros(len(x), dtype=torch.long)), batch_size=16)


def framework_quantized_copy(model: nn.Module, config_path: Path, calibration_x: torch.Tensor) -> nn.Module:
    model = copy.deepcopy(model).eval()
    model, _ = apply_quantization(model, load_quant_config(config_path), inplace=True)
    calibrate_model(model, calibration_loader(calibration_x), torch.device("cpu"), 4)
    return model.eval()


def nvidia_quantized_copy(model: nn.Module, calibration_x: torch.Tensor) -> tuple[nn.Module, dict]:
    model = copy.deepcopy(model).eval()
    model, replaced = apply_nvidia_quantization(model)
    calibrate_nvidia_model(
        model,
        calibration_loader(calibration_x),
        torch.device("cpu"),
        torch.float32,
        4,
        lambda batch: batch[0],
    )
    return model.eval(), {"quant_layers": len(replaced), **nvidia_quant_summary(model)}


def distributions() -> dict[str, torch.Tensor]:
    return {
        "normal": torch.randn(32, 32),
        "uniform": torch.empty(32, 32).uniform_(-3, 3),
        "boundary": torch.tensor([-100.0, -10.0, -1.0, -0.0, 0.0, 1.0, 10.0, 100.0]).repeat(32, 4),
    }


def evaluate_l1() -> dict:
    linear = nn.Sequential(nn.Linear(32, 16)).eval()
    calibration_x = torch.randn(64, 32)
    candidates = {
        "fp32": (copy.deepcopy(linear), {}),
        "nvidia_ptq": nvidia_quantized_copy(linear, calibration_x),
        "framework_w8a8": (
            framework_quantized_copy(linear, ROOT / "scripts" / "qconv_qlinear_w8a8_fake_int.yaml", calibration_x),
            {},
        ),
    }
    results = {}
    for mode, (candidate_model, summary) in candidates.items():
        cases = {}
        with torch.no_grad():
            for name, x in distributions().items():
                reference = linear(x)
                candidate = dequantize_model_output(candidate_model(x))
                cases[name] = tensor_metrics(reference, candidate)
        results[mode] = {"model": "Linear(32,16)", "mode": mode, "cases": cases, **summary}
    return results


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(x)))


def capture_layers(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    outputs = {}
    handles = []
    for name in ("fc1", "fc2"):
        module = model.get_submodule(name)

        def save_output(_module, _args, output, layer_name=name):
            outputs[layer_name] = output.dequantize() if isinstance(output, QTensor) else output.detach()

        handles.append(module.register_forward_hook(save_output))
    with torch.no_grad():
        output = dequantize_model_output(model(x))
    for handle in handles:
        handle.remove()
    return output, outputs


def evaluate_l2() -> dict:
    model = TinyMLP().eval()
    calibration_x = torch.randn(64, 32)
    evaluation_x = torch.randn(32, 32)
    reference_output, reference_layers = capture_layers(model, evaluation_x)
    candidates = {
        "fp32": (copy.deepcopy(model), {}),
        "nvidia_ptq": nvidia_quantized_copy(model, calibration_x),
        "framework_w8a8": (
            framework_quantized_copy(model, ROOT / "scripts" / "qconv_qlinear_w8a8_fake_int.yaml", calibration_x),
            {},
        ),
    }
    results = {}
    for mode, (candidate_model, summary) in candidates.items():
        candidate_output, candidate_layers = capture_layers(candidate_model, evaluation_x)
        layer_results = {}
        for name in reference_layers:
            layer_results[name] = {
                **tensor_metrics(reference_layers[name], candidate_layers[name]),
                "kl_divergence": kl_metric(reference_layers[name], candidate_layers[name]),
            }
        results[mode] = {
            "model": "TinyMLP(32,64,10)",
            "mode": mode,
            "layers": layer_results,
            "model_output": {
                **tensor_metrics(reference_output, candidate_output),
                "kl_divergence": kl_metric(reference_output, candidate_output),
            },
            **summary,
        }
    return results


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    result = {
        "seed": args.seed,
        "implementation": "fake quantization; no bit-exact integer kernel",
        "bit_exact": {"status": "not_applicable", "reason": "Explicitly deferred for fake quantization"},
        "l1_operator": evaluate_l1(),
        "l2_layer": evaluate_l2(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
