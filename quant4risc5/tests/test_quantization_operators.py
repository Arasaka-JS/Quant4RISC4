import copy

import torch
from torch import nn

from quant4risc5.quantization.api import freeze_quantization
from quant4risc5.quantization.modules import QLinear, QTensor


def _config(*, activation_enabled=True, dequant_enabled=False, activation="none"):
    return {
        "activation": {
            "source_dtype": "fp32",
            "pre_float_cast": {"enabled": not activation_enabled, "dtype": "fp16"},
            "quant": {
                "enabled": activation_enabled,
                "mode": "static",
                "dtype": "int8",
                "granularity": "per_tensor",
                "zero_point_policy": "symmetric",
            },
        },
        "weight": {
            "source_dtype": "fp32",
            "quant": {
                "enabled": True,
                "mode": "static",
                "dtype": "int8",
                "granularity": "per_channel",
                "axis": 0,
                "zero_point_policy": "symmetric",
            },
        },
        "bias": {"enabled": True, "dtype": "fp16"},
        "compute": {
            "accumulator_dtype": "fp32",
            "float_cast": {"enabled": True, "output_dtype": "fp16"},
        },
        "epilogue": {"fuse_bias": True, "activation": activation},
        "requant": {"enable": activation_enabled, "output_dtype": "int8"},
        "dequant": {"enabled": dequant_enabled, "output_dtype": "fp16"},
    }


def _calibrate(module, x):
    module(x)
    freeze_quantization(module)


def test_qlinear_w8a8_returns_int8_qtensor_and_dequantizes_to_fp16():
    torch.manual_seed(1)
    module = QLinear(nn.Linear(8, 4), _config())
    x = torch.randn(3, 8)
    _calibrate(module, x)

    output = module(x)

    assert isinstance(output, QTensor)
    assert output.q.dtype == torch.int8
    assert output.dequantize().dtype == torch.float16
    assert torch.isfinite(output.dequantize()).all()


def test_qlinear_w8a16_matches_manual_fake_quant_reference():
    torch.manual_seed(2)
    linear = nn.Linear(8, 4)
    module = QLinear(copy.deepcopy(linear), _config(activation_enabled=False, dequant_enabled=True))
    x = torch.randn(3, 8)
    _calibrate(module, x)

    weight = module._quant_weight().to(torch.float16)
    expected = torch.nn.functional.linear(x.to(torch.float16), weight, None).float().to(torch.float16)
    expected = expected + linear.bias.to(torch.float16)

    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


def test_epilogue_relu6_runs_before_requant():
    linear = nn.Linear(2, 2)
    linear.weight.data.fill_(10)
    linear.bias.data.fill_(-5)
    module = QLinear(linear, _config(activation="relu6"))
    x = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])
    _calibrate(module, x)

    output = module(x).dequantize()

    assert output.min() >= 0
    assert output.max() <= 6.01


def test_residual_add_dequantizes_inputs_and_returns_fp16():
    first = QTensor(torch.tensor([1, 2], dtype=torch.int8), torch.tensor([0.5]), torch.tensor([0]), torch.float16)
    second = QTensor(torch.tensor([2, 4], dtype=torch.int8), torch.tensor([0.25]), torch.tensor([0]), torch.float16)

    output = first + second

    assert output.dtype == torch.float16
    torch.testing.assert_close(output, torch.tensor([1.0, 2.0], dtype=torch.float16))


def test_qtensor_cat_preserves_int8_quantized_representation():
    first = QTensor(torch.tensor([[1, 2]], dtype=torch.int8), torch.tensor([0.5]), torch.tensor([0]), torch.float16)
    second = QTensor(torch.tensor([[3, 4]], dtype=torch.int8), torch.tensor([0.5]), torch.tensor([0]), torch.float16)

    output = torch.cat([first, second], dim=0)

    assert isinstance(output, QTensor)
    assert output.q.dtype == torch.int8
    assert output.shape == (2, 2)


def test_qtensor_scalar_multiply_dequantizes_to_fp16():
    value = QTensor(torch.tensor([2, 4], dtype=torch.int8), torch.tensor([0.25]), torch.tensor([0]), torch.float16)

    output = value * 0.5

    assert output.dtype == torch.float16
    torch.testing.assert_close(output, torch.tensor([0.25, 0.5], dtype=torch.float16))


def test_mixed_fp16_bf16_config_is_rejected():
    config = _config()
    config["compute"]["float_cast"]["output_dtype"] = "bf16"

    try:
        QLinear(nn.Linear(2, 2), config)
    except ValueError as error:
        assert "All 16-bit data" in str(error)
    else:
        raise AssertionError("mixed fp16/bf16 config must fail")
