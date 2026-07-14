import copy

import torch


DTYPES = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int32": torch.int32,
}
LOW_PRECISION_FLOATS = {torch.float16, torch.bfloat16}
ACCUMULATOR_MODES = {"fp32", "int32", "partial-int32"}


def dtype_from_name(value, field: str, default: torch.dtype | None = None) -> torch.dtype:
    if value is None:
        if default is None:
            raise ValueError(f"Missing required dtype: {field}")
        return default
    dtype = DTYPES.get(str(value).lower())
    if dtype is None:
        raise ValueError(f"Unsupported dtype for {field}: {value}")
    return dtype


def _reject_unknown(config: dict, allowed: set[str], path: str) -> None:
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"Unsupported fields under {path}: {', '.join(unknown)}")


def _validate_quant_range(config: dict, path: str) -> None:
    quant_min = int(config.get("quant_min", -128))
    quant_max = int(config.get("quant_max", 127))
    if quant_min >= quant_max:
        raise ValueError(f"{path}.quant_min must be less than quant_max")
    dtype = dtype_from_name(config.get("dtype", "int8"), f"{path}.dtype")
    if dtype != torch.int8:
        raise ValueError(f"{path}.dtype must be int8 for the hardware-aligned fake-quant backend")
    info = torch.iinfo(dtype)
    if quant_min < info.min or quant_max > info.max:
        raise ValueError(f"{path} range [{quant_min}, {quant_max}] exceeds int8 range")


def _validate_quant_block(config: dict, path: str, *, activation: bool) -> None:
    _reject_unknown(
        config,
        {
            "enabled",
            "mode",
            "dtype",
            "granularity",
            "axis",
            "scale_dtype",
            "zero_point_policy",
            "zero_point_dtype",
            "quant_min",
            "quant_max",
            "scale",
            "zero_point",
            "calibrator",
            "num_bins",
            "histogram_method",
            "percentile",
            "start_bin",
            "stride",
        },
        path,
    )
    if not bool(config.get("enabled", True)):
        return
    if str(config.get("mode", "static")).lower() != "static":
        raise ValueError(f"{path}.mode must be static for the hardware-aligned fake-quant backend")
    granularity = str(config.get("granularity", "per_tensor" if activation else "per_channel")).lower()
    allowed_granularities = {"per_tensor"} if activation else {"per_tensor", "per_channel"}
    if granularity not in allowed_granularities:
        raise ValueError(f"Unsupported {path}.granularity: {granularity}")
    if str(config.get("zero_point_policy", "symmetric")).lower() != "symmetric":
        raise ValueError(f"{path}.zero_point_policy must be symmetric")
    _validate_quant_range(config, path)
    scale_dtype = dtype_from_name(config.get("scale_dtype", "fp16"), f"{path}.scale_dtype")
    if scale_dtype not in LOW_PRECISION_FLOATS:
        raise ValueError(f"{path}.scale_dtype must be fp16 or bf16")
    zero_point_dtype = dtype_from_name(config.get("zero_point_dtype", "int32"), f"{path}.zero_point_dtype")
    if zero_point_dtype != torch.int32:
        raise ValueError(f"{path}.zero_point_dtype must be int32")


def _validate_requant_block(config: dict) -> None:
    if not bool(config.get("enable", False)):
        return
    if dtype_from_name(config.get("output_dtype", "int8"), "epilogue.requant.output_dtype") != torch.int8:
        raise ValueError("epilogue.requant.output_dtype must be int8")
    quant_min = int(config.get("quant_min", -128))
    quant_max = int(config.get("quant_max", 127))
    if quant_min < -128 or quant_max > 127 or quant_min >= quant_max:
        raise ValueError("epilogue.requant range must be a valid int8 range")
    if str(config.get("zero_point_policy", "symmetric")).lower() != "symmetric":
        raise ValueError("epilogue.requant.zero_point_policy must be symmetric")
    if dtype_from_name(config.get("zero_point_dtype", "int32"), "epilogue.requant.zero_point_dtype") != torch.int32:
        raise ValueError("epilogue.requant.zero_point_dtype must be int32")


def normalize_operator_config(config: dict, expected_op_type: str | None = None) -> dict:
    op = copy.deepcopy(config or {})
    _reject_unknown(
        op,
        {"op_type", "name", "role", "activation", "weight", "bias", "compute", "float_cast", "epilogue", "dequant"},
        "operator",
    )
    if "requant" in op:
        raise ValueError("Legacy top-level requant is not supported; use epilogue.requant")

    op_type = str(op.get("op_type", expected_op_type or "")).lower()
    if expected_op_type and op_type and op_type != expected_op_type.lower():
        raise ValueError(f"Operator has op_type={op.get('op_type')}, expected {expected_op_type}")

    activation = op.setdefault("activation", {})
    _reject_unknown(activation, {"source_dtype", "pre_float_cast", "quant", "calibration"}, "activation")
    activation.setdefault("source_dtype", "fp32")
    activation_source_dtype = dtype_from_name(activation["source_dtype"], "activation.source_dtype")
    if activation_source_dtype not in {torch.float32, torch.float16, torch.bfloat16}:
        raise ValueError("activation.source_dtype must be fp32, fp16, or bf16 for fake quant")
    pre_float_cast = activation.setdefault("pre_float_cast", {})
    _reject_unknown(pre_float_cast, {"enabled", "dtype", "rounding"}, "activation.pre_float_cast")
    pre_float_cast.setdefault("enabled", True)
    pre_float_cast.setdefault("dtype", "fp16")
    pre_float_cast.setdefault("rounding", "nearest_even")
    if pre_float_cast["rounding"] != "nearest_even":
        raise ValueError("activation.pre_float_cast.rounding must be nearest_even")
    activation_quant = activation.setdefault("quant", {})
    activation_quant.setdefault("enabled", True)
    activation_quant.setdefault("mode", "static")
    activation_quant.setdefault("dtype", "int8")
    activation_quant.setdefault("granularity", "per_tensor")
    activation_quant.setdefault("axis", -1)
    activation_quant.setdefault("scale_dtype", pre_float_cast["dtype"])
    activation_quant.setdefault("zero_point_policy", "symmetric")
    activation_quant.setdefault("zero_point_dtype", "int32")
    activation_quant.setdefault("quant_min", -128)
    activation_quant.setdefault("quant_max", 127)
    _validate_quant_block(activation_quant, "activation.quant", activation=True)

    calibration = activation.setdefault("calibration", {})
    _reject_unknown(
        calibration,
        {"method", "num_bins", "histogram_method", "percentile", "start_bin", "stride"},
        "activation.calibration",
    )

    weight = op.setdefault("weight", {})
    _reject_unknown(weight, {"source_dtype", "prequantized", "quant"}, "weight")
    weight.setdefault("source_dtype", "fp32")
    weight_source_dtype = dtype_from_name(weight["source_dtype"], "weight.source_dtype")
    if weight_source_dtype not in {torch.float32, torch.float16, torch.bfloat16, torch.int8}:
        raise ValueError("weight.source_dtype must be fp32, fp16, bf16, or int8")
    weight.setdefault("prequantized", False)
    weight_quant = weight.setdefault("quant", {})
    weight_quant.setdefault("enabled", True)
    weight_quant.setdefault("mode", "static")
    weight_quant.setdefault("dtype", "int8")
    weight_quant.setdefault("granularity", "per_channel")
    weight_quant.setdefault("axis", 0)
    weight_quant.setdefault("scale_dtype", pre_float_cast["dtype"])
    weight_quant.setdefault("zero_point_policy", "symmetric")
    weight_quant.setdefault("zero_point_dtype", "int32")
    weight_quant.setdefault("quant_min", -128)
    weight_quant.setdefault("quant_max", 127)
    _validate_quant_block(weight_quant, "weight.quant", activation=False)
    if weight["prequantized"] and weight_quant.get("scale") is None:
        raise ValueError("weight.prequantized=true requires weight.quant.scale")

    bias = op.setdefault("bias", {})
    _reject_unknown(bias, {"enabled", "dtype"}, "bias")
    bias.setdefault("enabled", True)
    bias.setdefault("dtype", pre_float_cast["dtype"])

    compute = op.setdefault("compute", {})
    _reject_unknown(
        compute,
        {"kernel_type", "input_dtype", "weight_dtype", "compute_dtype", "accumulator_dtype", "partial_sum"},
        "compute",
    )
    if "float_cast" in compute:
        raise ValueError("Legacy compute.float_cast is not supported; use top-level float_cast")
    expected_kernel = "conv2d" if op_type == "qconv" else "matmul" if op_type == "qlinear" else None
    if expected_kernel:
        kernel_type = str(compute.get("kernel_type", expected_kernel)).lower()
        if kernel_type != expected_kernel:
            raise ValueError(f"compute.kernel_type must be {expected_kernel} for {expected_op_type}")
        compute["kernel_type"] = expected_kernel

    activation_enabled = bool(activation_quant["enabled"])
    weight_enabled = bool(weight_quant["enabled"])
    if activation_enabled and not weight_enabled:
        raise ValueError("W8A8 activation quantization requires weight quantization")
    if pre_float_cast["enabled"]:
        low_dtype_name = str(pre_float_cast["dtype"]).lower()
        low_dtype = dtype_from_name(low_dtype_name, "activation.pre_float_cast.dtype")
    else:
        low_dtype = activation_source_dtype
        low_dtype_name = str(activation["source_dtype"]).lower()
    if low_dtype not in LOW_PRECISION_FLOATS:
        raise ValueError("activation must be cast to fp16 or bf16 before hardware-aligned fake quant")

    if activation_enabled and weight_enabled:
        compute.setdefault("input_dtype", "int8")
        compute.setdefault("weight_dtype", "int8")
        compute.setdefault("compute_dtype", "integer")
        if str(compute["input_dtype"]).lower() != "int8" or str(compute["weight_dtype"]).lower() != "int8":
            raise ValueError("W8A8 compute input_dtype and weight_dtype must both be int8")
        if str(compute["compute_dtype"]).lower() != "integer":
            raise ValueError("W8A8 compute.compute_dtype must be integer")
    elif weight_enabled:
        compute.setdefault("input_dtype", low_dtype_name)
        compute.setdefault("weight_dtype", low_dtype_name)
        compute.setdefault("compute_dtype", "floating")
        if dtype_from_name(compute["input_dtype"], "compute.input_dtype") != low_dtype:
            raise ValueError("W8A16 compute.input_dtype must match the configured FP16/BF16 dtype")
        if dtype_from_name(compute["weight_dtype"], "compute.weight_dtype") != low_dtype:
            raise ValueError("W8A16 compute.weight_dtype must match the configured FP16/BF16 dtype")
    else:
        compute["input_dtype"] = low_dtype_name
        compute["weight_dtype"] = low_dtype_name
        compute["compute_dtype"] = "floating"

    accumulator_mode = str(compute.get("accumulator_dtype", "fp32")).lower()
    if accumulator_mode not in ACCUMULATOR_MODES:
        raise ValueError(f"Unsupported compute.accumulator_dtype: {accumulator_mode}")
    if not activation_enabled and accumulator_mode != "fp32":
        raise ValueError("W8A16 compute.accumulator_dtype must be fp32")
    compute["accumulator_dtype"] = accumulator_mode
    partial_sum = compute.setdefault("partial_sum", {})
    _reject_unknown(partial_sum, {"group_size"}, "compute.partial_sum")
    partial_sum.setdefault("group_size", 32)
    if accumulator_mode == "partial-int32" and int(partial_sum["group_size"]) != 32:
        raise ValueError("Partial-INT32 group_size must be 32 channels")

    float_cast = op.setdefault("float_cast", {})
    _reject_unknown(float_cast, {"enabled", "input_dtype", "output_dtype", "rounding"}, "float_cast")
    float_cast.setdefault("enabled", True)
    float_cast.setdefault("input_dtype", "fp32")
    float_cast.setdefault("output_dtype", low_dtype_name)
    float_cast.setdefault("rounding", "nearest_even")
    if dtype_from_name(float_cast["input_dtype"], "float_cast.input_dtype") != torch.float32:
        raise ValueError("fake quant uses FP32 GEMM, so float_cast.input_dtype must be fp32")
    if float_cast["rounding"] != "nearest_even":
        raise ValueError("float_cast.rounding must be nearest_even")

    epilogue = op.setdefault("epilogue", {})
    _reject_unknown(epilogue, {"fuse_bias", "activation", "requant"}, "epilogue")
    epilogue.setdefault("fuse_bias", True)
    epilogue.setdefault("activation", "none")
    if str(epilogue["activation"]).lower() not in {"none", "relu", "relu6"}:
        raise ValueError(f"Unsupported epilogue.activation: {epilogue['activation']}")
    requant = epilogue.setdefault("requant", {})
    _reject_unknown(
        requant,
        {
            "enable",
            "output_dtype",
            "quant_min",
            "quant_max",
            "zero_point_policy",
            "zero_point_dtype",
            "scale",
            "zero_point",
            "output_scale",
            "output_zero_point",
        },
        "epilogue.requant",
    )
    requant.setdefault("enable", False)
    requant.setdefault("output_dtype", "int8")
    requant.setdefault("quant_min", -128)
    requant.setdefault("quant_max", 127)
    requant.setdefault("zero_point_policy", "symmetric")
    requant.setdefault("zero_point_dtype", "int32")
    _validate_requant_block(requant)

    dequant = op.setdefault("dequant", {})
    _reject_unknown(dequant, {"enabled", "output_dtype"}, "dequant")
    dequant.setdefault("enabled", True)
    dequant.setdefault("output_dtype", low_dtype_name)

    consistent_low_dtypes = {
        dtype_from_name(bias["dtype"], "bias.dtype"),
        dtype_from_name(float_cast["output_dtype"], "float_cast.output_dtype"),
        dtype_from_name(dequant["output_dtype"], "dequant.output_dtype"),
    }
    if pre_float_cast["enabled"]:
        consistent_low_dtypes.add(low_dtype)
    if not consistent_low_dtypes.issubset(LOW_PRECISION_FLOATS) or len(consistent_low_dtypes) != 1:
        raise ValueError("All FP16/BF16 operator data must consistently use either fp16 or bf16")

    return op


def validate_quant_config(config: dict) -> dict:
    normalized = copy.deepcopy(config or {})
    _reject_unknown(
        normalized,
        {"quantization", "layer_selection", "defaults", "operators", "QLinearOp", "QConvOp"},
        "root",
    )
    quantization = normalized.setdefault("quantization", {})
    _reject_unknown(quantization, {"enabled", "algorithm", "calibration"}, "quantization")
    quantization.setdefault("enabled", True)
    quantization.setdefault("algorithm", "hardware_aligned_fake_quant")
    if quantization["algorithm"] != "hardware_aligned_fake_quant":
        raise ValueError("quantization.algorithm must be hardware_aligned_fake_quant")
    calibration = quantization.setdefault("calibration", {})
    _reject_unknown(calibration, {"enabled", "num_batches"}, "quantization.calibration")
    calibration.setdefault("enabled", True)
    calibration.setdefault("num_batches", 10)

    if "defaults" in normalized:
        normalized["defaults"] = normalize_operator_config(normalized["defaults"])
    if "QLinearOp" in normalized:
        normalized["QLinearOp"] = normalize_operator_config(normalized["QLinearOp"], "QLinear")
    if "QConvOp" in normalized:
        normalized["QConvOp"] = normalize_operator_config(normalized["QConvOp"], "QConv")
    if "operators" in normalized:
        operators = []
        for operator in normalized["operators"] or []:
            expected = operator.get("op_type")
            if expected not in {"QLinear", "QConv"}:
                raise ValueError(f"operators entry has unsupported op_type: {expected}")
            operators.append(normalize_operator_config(operator, expected))
        normalized["operators"] = operators
    return normalized
