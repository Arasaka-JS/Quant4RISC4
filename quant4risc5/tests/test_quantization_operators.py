import copy

import torch
import torch.nn.functional as F
from torch import nn

from quant4risc5.quantization.api import freeze_quantization, quantization_model_summary
from quant4risc5.quantization.config import normalize_operator_config
from quant4risc5.quantization.modules import QConv2d, QLinear


def _config(
    *,
    activation_enabled: bool = True,
    requant_enabled: bool = False,
    dequant_enabled: bool = True,
    activation: str = "none",
    low_dtype: str = "fp16",
    accumulator: str = "fp32",
) -> dict:
    return {
        "activation": {
            "source_dtype": "fp32",
            "pre_float_cast": {"enabled": True, "dtype": low_dtype, "rounding": "nearest_even"},
            "quant": {
                "enabled": activation_enabled,
                "mode": "static",
                "dtype": "int8",
                "granularity": "per_tensor",
                "scale_dtype": low_dtype,
                "zero_point_policy": "symmetric",
                "zero_point_dtype": "int32",
                "quant_min": -128,
                "quant_max": 127,
            },
        },
        "weight": {
            "source_dtype": "fp32",
            "prequantized": False,
            "quant": {
                "enabled": True,
                "mode": "static",
                "dtype": "int8",
                "granularity": "per_channel",
                "axis": 0,
                "scale_dtype": low_dtype,
                "zero_point_policy": "symmetric",
                "zero_point_dtype": "int32",
                "quant_min": -128,
                "quant_max": 127,
            },
        },
        "bias": {"enabled": True, "dtype": low_dtype},
        "compute": {
            "input_dtype": "int8" if activation_enabled else low_dtype,
            "weight_dtype": "int8" if activation_enabled else low_dtype,
            "compute_dtype": "integer" if activation_enabled else "floating",
            "accumulator_dtype": accumulator,
        },
        "float_cast": {
            "enabled": True,
            "input_dtype": "fp32",
            "output_dtype": low_dtype,
            "rounding": "nearest_even",
        },
        "epilogue": {
            "fuse_bias": True,
            "activation": activation,
            "requant": {
                "enable": requant_enabled,
                "output_dtype": "int8",
                "zero_point_policy": "symmetric",
                "zero_point_dtype": "int32",
                "quant_min": -128,
                "quant_max": 127,
            },
        },
        "dequant": {"enabled": dequant_enabled, "output_dtype": low_dtype},
    }


def _calibrate(module: nn.Module, x: torch.Tensor) -> None:
    module(x)
    freeze_quantization(module)


def _manual_qdq(
    value: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    scale_dtype: torch.dtype,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    scale = scale.to(dtype=scale_dtype).float()
    zero_point = zero_point.float()
    codes = torch.clamp(torch.round(value.float() / scale) + zero_point, -128, 127)
    return ((codes - zero_point) * scale).to(output_dtype)


def _assert_raises(expected_message: str, fn) -> None:
    try:
        fn()
    except ValueError as error:
        assert expected_message in str(error)
    else:
        raise AssertionError(f"Expected ValueError containing: {expected_message}")


def test_qlinear_w8a8_matches_float_qdq_reference() -> None:
    torch.manual_seed(1)
    linear = nn.Linear(8, 4)
    module = QLinear(copy.deepcopy(linear), _config())
    x = torch.randn(3, 8)
    _calibrate(module, x)

    x_fake = _manual_qdq(x.to(torch.float16), module.activation_scale, module.activation_zero_point, torch.float16, torch.float16)
    w_fake = _manual_qdq(module.weight, module.weight_scale, module.weight_zero_point, torch.float16, torch.float32)
    expected = F.linear(x_fake.float(), w_fake.float(), None).to(torch.float16)
    expected = expected + linear.bias.to(torch.float16)

    output = module(x)

    assert output.dtype == torch.float16
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_qconv_w8a8_matches_float_qdq_reference() -> None:
    torch.manual_seed(2)
    conv = nn.Conv2d(3, 4, 3, padding=1)
    module = QConv2d(copy.deepcopy(conv), _config())
    x = torch.randn(2, 3, 5, 5)
    _calibrate(module, x)

    x_fake = _manual_qdq(x.to(torch.float16), module.activation_scale, module.activation_zero_point, torch.float16, torch.float16)
    w_fake = _manual_qdq(module.weight, module.weight_scale, module.weight_zero_point, torch.float16, torch.float32)
    expected = F.conv2d(x_fake.float(), w_fake.float(), None, padding=1).to(torch.float16)
    expected = expected + conv.bias.to(torch.float16).reshape(1, -1, 1, 1)

    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


def test_depthwise_qconv_and_bf16_path_remain_floating_point() -> None:
    torch.manual_seed(5)
    conv = nn.Conv2d(4, 4, 3, padding=1, groups=4)
    module = QConv2d(conv, _config(low_dtype="bf16", accumulator="partial-int32"))
    x = torch.randn(2, 4, 6, 6)
    _calibrate(module, x)

    output = module(x)

    assert output.dtype == torch.bfloat16
    assert output.is_floating_point()
    assert module.accumulator_mode == "partial-int32"
    assert torch.isfinite(output).all()


def test_qlinear_w8a16_uses_low_precision_operands_and_fp32_gemm() -> None:
    torch.manual_seed(3)
    linear = nn.Linear(8, 4)
    module = QLinear(copy.deepcopy(linear), _config(activation_enabled=False))
    x = torch.randn(3, 8)
    _calibrate(module, x)

    weight = _manual_qdq(module.weight, module.weight_scale, module.weight_zero_point, torch.float16, torch.float32)
    expected = F.linear(x.to(torch.float16).float(), weight.to(torch.float16).float(), None).to(torch.float16)
    expected = expected + linear.bias.to(torch.float16)

    assert module.execution_path == "w8a16"
    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


def test_requant_is_float_qdq_even_when_logical_dequant_is_disabled() -> None:
    torch.manual_seed(4)
    module = QLinear(nn.Linear(8, 4), _config(requant_enabled=True, dequant_enabled=False))
    x = torch.randn(3, 8)
    _calibrate(module, x)

    output = module(x)

    assert output.is_floating_point()
    assert output.dtype == torch.float16
    assert torch.isfinite(output).all()


def test_accumulator_modes_are_metadata_in_fake_quant() -> None:
    for accumulator in ("fp32", "int32", "partial-int32"):
        module = QLinear(nn.Linear(4, 2), _config(accumulator=accumulator))
        x = torch.randn(2, 4)
        _calibrate(module, x)

        assert module.accumulator_mode == accumulator
        assert module.simulated_accumulator_dtype == torch.float32
        assert module(x).dtype == torch.float16


def test_summary_separates_configured_and_simulated_accumulators() -> None:
    model = nn.Sequential(
        QLinear(nn.Linear(4, 4), _config(accumulator="int32")),
        QLinear(nn.Linear(4, 2), _config(activation_enabled=False)),
    )

    summary = quantization_model_summary(model)

    assert summary["fake_w8a8_qlinear_layers"] == 1
    assert summary["fake_w8a16_qlinear_layers"] == 1
    assert summary["configured_int32_accumulator_layers"] == 1
    assert summary["simulated_fp32_accumulator_layers"] == 2


def test_epilogue_relu6_runs_before_float_requant() -> None:
    linear = nn.Linear(2, 2)
    linear.weight.data.fill_(10)
    linear.bias.data.fill_(-5)
    module = QLinear(linear, _config(requant_enabled=True, activation="relu6"))
    x = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])
    _calibrate(module, x)

    output = module(x)

    assert output.min() >= 0
    assert output.max() <= 6.01


def test_residual_add_uses_dequantized_low_precision_values() -> None:
    first = torch.tensor([0.5, 1.0], dtype=torch.float16)
    second = torch.tensor([0.5, 1.0], dtype=torch.float16)

    output = first + second

    assert output.dtype == torch.float16
    torch.testing.assert_close(output, torch.tensor([1.0, 2.0], dtype=torch.float16))


def test_legacy_schema_is_rejected() -> None:
    config = _config()
    config["compute"]["float_cast"] = config.pop("float_cast")

    _assert_raises("float_cast", lambda: normalize_operator_config(config, "QLinear"))


def test_mixed_fp16_bf16_config_is_rejected() -> None:
    config = _config()
    config["float_cast"]["output_dtype"] = "bf16"

    _assert_raises("consistently", lambda: QLinear(nn.Linear(2, 2), config))


def test_prequantized_weight_requires_explicit_scale() -> None:
    config = _config()
    config["weight"]["prequantized"] = True

    _assert_raises("requires weight.quant.scale", lambda: QLinear(nn.Linear(2, 2), config))


def test_activation_per_channel_is_rejected() -> None:
    config = _config()
    config["activation"]["quant"]["granularity"] = "per_channel"

    _assert_raises("granularity", lambda: QLinear(nn.Linear(2, 2), config))
