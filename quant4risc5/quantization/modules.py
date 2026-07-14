import torch
import torch.nn.functional as F
from torch import nn

from .config import dtype_from_name, normalize_operator_config
from .observers import HistogramObserver, MinMaxObserver, symmetric_scale


FLOAT_DTYPES = {torch.float32, torch.float16, torch.bfloat16}
INT_DTYPES = {torch.int8, torch.uint8, torch.int32}


def dequantize_fake_output(x):
    if isinstance(x, tuple):
        return tuple(dequantize_fake_output(item) for item in x)
    if isinstance(x, list):
        return [dequantize_fake_output(item) for item in x]
    if isinstance(x, dict):
        return {key: dequantize_fake_output(value) for key, value in x.items()}
    return x


def _dtype(name: str | None, default: torch.dtype) -> torch.dtype:
    return dtype_from_name(name, "operator dtype", default)


def _as_scalar_tensor(value, device: torch.device) -> torch.Tensor | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, dtype=torch.float32)
    return torch.as_tensor(value, device=device, dtype=torch.float32)


def _zero_point_dtype(config: dict) -> torch.dtype:
    return _dtype(config.get("zero_point_dtype"), torch.int32)


def _cast_floating(x: torch.Tensor, dtype: torch.dtype, rounding: str | None = None) -> torch.Tensor:
    if not x.is_floating_point() or x.dtype == dtype:
        return x
    if rounding not in (None, "nearest_even"):
        raise ValueError(f"Unsupported floating cast rounding: {rounding}")
    return x.to(dtype)


def _cast_to_dtype(x: torch.Tensor, dtype: torch.dtype, rounding: str | None = None) -> torch.Tensor:
    if x.dtype == dtype:
        return x
    if dtype in FLOAT_DTYPES:
        return _cast_floating(x.float() if not x.is_floating_point() else x, dtype, rounding)
    if dtype in INT_DTYPES:
        if rounding not in (None, "nearest_even"):
            raise ValueError(f"Unsupported integer cast rounding: {rounding}")
        return torch.round(x.float()).to(dtype)
    return x.to(dtype)


class QuantMixin:
    def _init_quant(self, config: dict, weight_axis: int) -> None:
        expected_op_type = "QConv" if isinstance(self, nn.Conv2d) else "QLinear"
        config = normalize_operator_config(config, expected_op_type)
        self.config = config
        activation = config.get("activation", {}) or {}
        weight = config.get("weight", {}) or {}
        self.activation_quant = activation.get("quant", {}) or {}
        self.weight_quant = weight.get("quant", {}) or {}
        self.activation_calibration = activation.get("calibration", {}) or {}
        self.pre_float_cast = activation.get("pre_float_cast", {}) or {}
        self.bias_config = config.get("bias", {}) or {}
        self.compute_config = config.get("compute", {}) or {}
        self.epilogue_config = config.get("epilogue", {}) or {}
        self.requant_config = self.epilogue_config.get("requant", {}) or {}
        self.dequant_config = config.get("dequant", {}) or {}

        self.activation_source_dtype = _dtype(activation.get("source_dtype"), torch.float32)
        self.weight_source_dtype = _dtype(weight.get("source_dtype"), torch.float32)
        self.prequantized_weight = bool(weight.get("prequantized", False))

        self.activation_enabled = bool(self.activation_quant.get("enabled", True))
        self.weight_enabled = bool(self.weight_quant.get("enabled", True))
        self.activation_mode = str(self.activation_quant.get("mode", "static")).lower()
        self.weight_mode = str(self.weight_quant.get("mode", "static")).lower()
        self.activation_granularity = str(self.activation_quant.get("granularity", "per_tensor"))
        self.weight_granularity = str(self.weight_quant.get("granularity", "per_channel"))
        self.activation_axis = int(self.activation_quant.get("axis", -1))
        self.weight_axis = int(self.weight_quant.get("axis", weight_axis))
        self.activation_quant_min = int(self.activation_quant.get("quant_min", -128))
        self.activation_quant_max = int(self.activation_quant.get("quant_max", 127))
        self.weight_quant_min = int(self.weight_quant.get("quant_min", -128))
        self.weight_quant_max = int(self.weight_quant.get("quant_max", 127))
        self.activation_quant_dtype = _dtype(self.activation_quant.get("dtype"), torch.int8)
        self.weight_quant_dtype = _dtype(self.weight_quant.get("dtype"), torch.int8)
        self.activation_scale_dtype = _dtype(self.activation_quant.get("scale_dtype"), torch.float32)
        self.weight_scale_dtype = _dtype(self.weight_quant.get("scale_dtype"), torch.float32)
        self.activation_zero_point_dtype = _zero_point_dtype(self.activation_quant)
        self.weight_zero_point_dtype = _zero_point_dtype(self.weight_quant)
        self.activation_zero_point_policy = str(self.activation_quant.get("zero_point_policy", "symmetric")).lower()
        self.weight_zero_point_policy = str(self.weight_quant.get("zero_point_policy", "symmetric")).lower()

        self.bias_enabled = bool(self.bias_config.get("enabled", True))
        self.bias_dtype = _dtype(self.bias_config.get("dtype"), torch.float32)
        self.accumulator_mode = str(self.compute_config.get("accumulator_dtype", "fp32")).lower()
        self.simulated_accumulator_dtype = torch.float32
        self.float_cast_config = config.get("float_cast", {}) or {}
        self.float_cast_enabled = bool(self.float_cast_config.get("enabled", True))
        self.float_cast_dtype = _dtype(self.float_cast_config.get("output_dtype"), self.bias_dtype)
        self.epilogue_activation = str(self.epilogue_config.get("activation", "none")).lower()
        self.epilogue_fuse_bias = bool(self.epilogue_config.get("fuse_bias", True))
        self.requant_enabled = bool(self.requant_config.get("enable", False))
        self.quant_active = self.activation_enabled or self.weight_enabled or self.requant_enabled
        self.output_dtype = _dtype(self.requant_config.get("output_dtype"), torch.int8)
        self.output_quant_min = int(self.requant_config.get("quant_min", self.activation_quant_min))
        self.output_quant_max = int(self.requant_config.get("quant_max", self.activation_quant_max))
        self.output_zero_point_policy = str(self.requant_config.get("zero_point_policy", "symmetric")).lower()
        self.output_zero_point_dtype = _zero_point_dtype(self.requant_config)
        self.dequant_enabled = bool(self.dequant_config.get("enabled", True))
        self.dequant_dtype = _dtype(self.dequant_config.get("output_dtype"), torch.float32)
        if self.activation_enabled and self.weight_enabled:
            self.execution_path = "w8a8"
        elif self.weight_enabled:
            self.execution_path = "w8a16"
        else:
            self.execution_path = "float"

        calibration_method = str(
            self.activation_calibration.get("method", self.activation_quant.get("calibrator", "minmax"))
        ).lower()
        if calibration_method == "histogram":
            if self.activation_granularity != "per_tensor":
                raise ValueError("Histogram activation calibration only supports per_tensor granularity")
            self.activation_observer = HistogramObserver(
                num_bins=int(self.activation_calibration.get("num_bins", self.activation_quant.get("num_bins", 2048))),
                method=str(self.activation_calibration.get("histogram_method", self.activation_quant.get("histogram_method", "percentile"))),
                percentile=float(self.activation_calibration.get("percentile", self.activation_quant.get("percentile", 99.99))),
                start_bin=int(self.activation_calibration.get("start_bin", self.activation_quant.get("start_bin", 128))),
                stride=int(self.activation_calibration.get("stride", self.activation_quant.get("stride", 1))),
            )
        else:
            self.activation_observer = MinMaxObserver(self.activation_granularity, self.activation_axis)
        self.weight_observer = MinMaxObserver(self.weight_granularity, self.weight_axis)
        self.output_observer = MinMaxObserver("per_tensor", -1)
        self.calibrating = True
        self.register_buffer("activation_scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("activation_zero_point", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("weight_zero_point", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("output_scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("output_zero_point", torch.zeros(1, dtype=torch.float32))


    def _quant_params(
        self,
        min_val: torch.Tensor,
        max_val: torch.Tensor,
        quant_min: int,
        quant_max: int,
        policy: str,
        explicit_scale=None,
        explicit_zero_point=None,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = device or min_val.device
        scale = _as_scalar_tensor(explicit_scale, device)
        zero_point = _as_scalar_tensor(explicit_zero_point, device)
        if scale is not None:
            if zero_point is None:
                zero_point = torch.zeros_like(scale)
            if not torch.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError("Quantization scale must contain finite positive values")
            if policy == "symmetric" and not torch.equal(zero_point, torch.zeros_like(zero_point)):
                raise ValueError("Symmetric quantization requires zero_point=0")
            return scale, zero_point

        if policy == "symmetric":
            return symmetric_scale(min_val, max_val, quant_min, quant_max).to(device), torch.zeros_like(min_val, device=device)

        eps = torch.tensor(torch.finfo(torch.float32).eps, device=device)
        scale = torch.clamp((max_val - min_val).to(device) / float(quant_max - quant_min), min=eps)
        zero_point = torch.clamp(torch.round(quant_min - min_val.to(device) / scale), quant_min, quant_max)
        return scale, zero_point

    def _activation_range(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(self.activation_observer, HistogramObserver):
            amax = self.activation_observer.amax(
                num_bits=8,
                unsigned=self.activation_quant_min >= 0,
            ).to(device=device)
            return -amax, amax
        return self.activation_observer.min_val, self.activation_observer.max_val

    def _dynamic_params(self, x: torch.Tensor, quant: dict, granularity: str, axis: int, quant_min: int, quant_max: int, policy: str):
        x_float = x.detach().float()
        if granularity == "per_channel":
            axis = axis if axis >= 0 else x_float.dim() + axis
            reduce_dims = [dim for dim in range(x_float.dim()) if dim != axis]
            min_val = x_float.amin(dim=reduce_dims, keepdim=True)
            max_val = x_float.amax(dim=reduce_dims, keepdim=True)
        else:
            min_val = x_float.min()
            max_val = x_float.max()
        return self._quant_params(
            min_val,
            max_val,
            quant_min,
            quant_max,
            policy,
            quant.get("scale"),
            quant.get("zero_point"),
            x.device,
        )

    def _quant_dequant(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        zero_point: torch.Tensor,
        quant_min: int,
        quant_max: int,
        scale_dtype: torch.dtype,
    ) -> torch.Tensor:
        compute = x.float()
        scale = scale.to(device=x.device, dtype=scale_dtype).to(dtype=compute.dtype)
        zero_point = zero_point.to(device=x.device, dtype=compute.dtype)
        q = torch.clamp(torch.round(compute / scale) + zero_point, quant_min, quant_max)
        return ((q.float() - zero_point) * scale).to(dtype=x.dtype if x.dtype in FLOAT_DTYPES else torch.float32)

    def _quantize_codes(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        zero_point: torch.Tensor,
        quant_min: int,
        quant_max: int,
    ) -> torch.Tensor:
        zp = zero_point.to(device=x.device, dtype=torch.float32)
        q = torch.clamp(
            torch.round(x.float() / scale.to(device=x.device)) + zp,
            quant_min,
            quant_max,
        )
        return q

    def _output_quant_params(self, y_real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        explicit_scale = self.requant_config.get("scale")
        if explicit_scale is None:
            explicit_scale = self.requant_config.get("output_scale")
        explicit_zero_point = self.requant_config.get("zero_point")
        if explicit_zero_point is None:
            explicit_zero_point = self.requant_config.get("output_zero_point")
        return self._quant_params(
            self.output_observer.min_val,
            self.output_observer.max_val,
            self.output_quant_min,
            self.output_quant_max,
            self.output_zero_point_policy,
            explicit_scale,
            explicit_zero_point,
            y_real.device,
        )

    def _prepare_activation(self, x: torch.Tensor) -> torch.Tensor:
        x = _cast_to_dtype(x, self.activation_source_dtype)
        if self.pre_float_cast.get("enabled", False):
            x = _cast_to_dtype(x, _dtype(self.pre_float_cast.get("dtype"), x.dtype), self.pre_float_cast.get("rounding"))
        return x

    def _quant_activation(self, x: torch.Tensor) -> torch.Tensor:
        if not self.activation_enabled:
            return self._prepare_activation(x)
        x = self._prepare_activation(x)
        if self.activation_mode == "dynamic":
            scale, zero_point = self._dynamic_params(
                x,
                self.activation_quant,
                self.activation_granularity,
                self.activation_axis,
                self.activation_quant_min,
                self.activation_quant_max,
                self.activation_zero_point_policy,
            )
            return self._quant_dequant(
                x,
                scale,
                zero_point,
                self.activation_quant_min,
                self.activation_quant_max,
                self.activation_scale_dtype,
            )
        if self.calibrating:
            self.activation_observer(x)
            return x
        return self._quant_dequant(
            x,
            self.activation_scale,
            self.activation_zero_point,
            self.activation_quant_min,
            self.activation_quant_max,
            self.activation_scale_dtype,
        )

    def _quant_weight(self) -> torch.Tensor:
        if not self.weight_enabled:
            return self.weight
        w = self.weight.float() if self.prequantized_weight else _cast_to_dtype(self.weight, self.weight_source_dtype)
        if self.prequantized_weight and self.weight_quant.get("scale") is not None:
            if not torch.equal(w.float(), torch.round(w.float())):
                raise ValueError("prequantized fake-quant weights must contain integer-valued codes")
            if w.min() < self.weight_quant_min or w.max() > self.weight_quant_max:
                raise ValueError("prequantized fake-quant weights exceed the configured int8 range")
            scale, zero_point = self._quant_params(
                torch.zeros(1, device=w.device),
                torch.zeros(1, device=w.device),
                self.weight_quant_min,
                self.weight_quant_max,
                self.weight_zero_point_policy,
                self.weight_quant.get("scale"),
                self.weight_quant.get("zero_point"),
                w.device,
            )
            scale = scale.to(device=w.device, dtype=self.weight_scale_dtype).float()
            return (w.float() - zero_point.to(w.device).float()) * scale
        if self.weight_mode == "dynamic":
            scale, zero_point = self._dynamic_params(
                w,
                self.weight_quant,
                self.weight_granularity,
                self.weight_axis,
                self.weight_quant_min,
                self.weight_quant_max,
                self.weight_zero_point_policy,
            )
            return self._quant_dequant(
                w,
                scale,
                zero_point,
                self.weight_quant_min,
                self.weight_quant_max,
                self.weight_scale_dtype,
            )
        if self.calibrating:
            self.weight_observer(w)
            return w
        return self._quant_dequant(
            w,
            self.weight_scale,
            self.weight_zero_point,
            self.weight_quant_min,
            self.weight_quant_max,
            self.weight_scale_dtype,
        )

    def _apply_bias(self, y: torch.Tensor) -> torch.Tensor:
        if not self.bias_enabled or self.bias is None:
            return y
        bias = _cast_to_dtype(self.bias, self.bias_dtype).to(device=y.device, dtype=y.dtype)
        if isinstance(self, nn.Conv2d):
            bias = bias.reshape(1, -1, *([1] * (y.dim() - 2)))
        return y + bias

    def _apply_epilogue(self, y: torch.Tensor) -> torch.Tensor:
        if self.epilogue_activation == "relu":
            return F.relu(y)
        if self.epilogue_activation == "relu6":
            return F.relu6(y)
        return y

    def _apply_float_cast(self, y: torch.Tensor) -> torch.Tensor:
        if not self.float_cast_enabled:
            return y
        return _cast_to_dtype(y, self.float_cast_dtype, self.float_cast_config.get("rounding"))

    def _fake_quant_compute(self, activation: torch.Tensor, weight: torch.Tensor, linear_or_conv) -> torch.Tensor:
        if self.execution_path == "w8a16":
            activation = activation.to(self.float_cast_dtype)
            weight = weight.to(self.float_cast_dtype)
        y = linear_or_conv(activation.float(), weight.float())
        y = self._apply_float_cast(y)
        y = self._apply_bias(y)
        y = self._apply_epilogue(y)
        return self._apply_requant_dequant(y)

    def _apply_requant_dequant(self, y: torch.Tensor) -> torch.Tensor:
        output_float_dtype = self.dequant_dtype if self.dequant_enabled else self.float_cast_dtype
        if not self.requant_enabled:
            return _cast_to_dtype(y, output_float_dtype)
        if self.calibrating:
            self.output_observer(y)
            return _cast_to_dtype(y, output_float_dtype)
        q = self._quantize_codes(
            y,
            self.output_scale,
            self.output_zero_point,
            self.output_quant_min,
            self.output_quant_max,
        )
        deq = (q.float() - self.output_zero_point.to(device=q.device)) * self.output_scale.to(device=q.device)
        return _cast_to_dtype(deq, output_float_dtype)

    def _native_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_floating_point() and x.dtype != self.weight.dtype:
            return x.to(dtype=self.weight.dtype)
        return x

    def freeze_quant(self) -> None:
        if self.activation_enabled:
            activation_min, activation_max = self._activation_range(self.activation_scale.device)
            self.activation_scale, self.activation_zero_point = self._quant_params(
                activation_min,
                activation_max,
                self.activation_quant_min,
                self.activation_quant_max,
                self.activation_zero_point_policy,
                self.activation_quant.get("scale"),
                self.activation_quant.get("zero_point"),
                self.activation_scale.device,
            )
        if self.weight_enabled:
            if self.prequantized_weight:
                weight_min = torch.zeros(1, device=self.weight_scale.device)
                weight_max = torch.zeros(1, device=self.weight_scale.device)
            else:
                self.weight_observer(_cast_to_dtype(self.weight, self.weight_source_dtype))
                weight_min = self.weight_observer.min_val
                weight_max = self.weight_observer.max_val
            self.weight_scale, self.weight_zero_point = self._quant_params(
                weight_min,
                weight_max,
                self.weight_quant_min,
                self.weight_quant_max,
                self.weight_zero_point_policy,
                self.weight_quant.get("scale"),
                self.weight_quant.get("zero_point"),
                self.weight_scale.device,
            )
        if self.requant_enabled:
            explicit_scale = self.requant_config.get("scale")
            if explicit_scale is None:
                explicit_scale = self.requant_config.get("output_scale")
            explicit_zero_point = self.requant_config.get("zero_point")
            if explicit_zero_point is None:
                explicit_zero_point = self.requant_config.get("output_zero_point")
            self.output_scale, self.output_zero_point = self._quant_params(
                self.output_observer.min_val,
                self.output_observer.max_val,
                self.output_quant_min,
                self.output_quant_max,
                self.output_zero_point_policy,
                explicit_scale,
                explicit_zero_point,
                self.output_scale.device,
            )
        self.calibrating = False


class QConv2d(QuantMixin, nn.Conv2d):
    def __init__(self, conv: nn.Conv2d, config: dict) -> None:
        super().__init__(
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
        self.weight.data.copy_(conv.weight.data)
        if conv.bias is not None:
            self.bias.data.copy_(conv.bias.data)
        self._init_quant(config, weight_axis=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.quant_active:
            x = self._native_input(x)
            return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        q_x = self._quant_activation(x)
        q_w = self._quant_weight().to(device=q_x.device)
        return self._fake_quant_compute(
            q_x,
            q_w,
            lambda activation, weight: F.conv2d(
                activation,
                weight,
                None,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            ),
        )


class QLinear(QuantMixin, nn.Linear):
    def __init__(self, linear: nn.Linear, config: dict) -> None:
        super().__init__(linear.in_features, linear.out_features, linear.bias is not None)
        self.weight.data.copy_(linear.weight.data)
        if linear.bias is not None:
            self.bias.data.copy_(linear.bias.data)
        self._init_quant(config, weight_axis=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.quant_active:
            x = self._native_input(x)
            return F.linear(x, self.weight, self.bias)
        q_x = self._quant_activation(x)
        q_w = self._quant_weight().to(device=q_x.device)
        return self._fake_quant_compute(q_x, q_w, lambda activation, weight: F.linear(activation, weight, None))
