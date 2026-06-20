import torch
import torch.nn.functional as F
from torch import nn

from .observers import MinMaxObserver, symmetric_scale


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
FLOAT_DTYPES = {torch.float32, torch.float16, torch.bfloat16}
INT_DTYPES = {torch.int8, torch.uint8, torch.int32}


def _dtype(name: str | None, default: torch.dtype) -> torch.dtype:
    if name is None:
        return default
    return DTYPES.get(str(name).lower(), default)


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
        self.config = config
        activation = config.get("activation", {}) or {}
        weight = config.get("weight", {}) or {}
        self.activation_quant = activation.get("quant", {}) or {}
        self.weight_quant = weight.get("quant", {}) or {}
        self.pre_float_cast = activation.get("pre_float_cast", {}) or {}
        self.bias_config = config.get("bias", {}) or {}
        self.epilogue_config = config.get("epilogue", {}) or {}
        self.requant_config = config.get("requant", {}) or {}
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
        self.epilogue_activation = str(self.epilogue_config.get("activation", "none")).lower()
        self.requant_enabled = bool(self.requant_config.get("enable", self.requant_config.get("enabled", False)))
        self.quant_active = self.activation_enabled or self.weight_enabled or self.requant_enabled
        self.output_dtype = _dtype(self.requant_config.get("output_dtype"), torch.int8)
        self.output_quant_min = int(self.requant_config.get("quant_min", self.activation_quant_min))
        self.output_quant_max = int(self.requant_config.get("quant_max", self.activation_quant_max))
        self.output_zero_point_policy = str(self.requant_config.get("zero_point_policy", "symmetric")).lower()
        self.output_zero_point_dtype = _zero_point_dtype(self.requant_config)
        self.dequant_enabled = bool(self.dequant_config.get("enabled", True))
        self.dequant_dtype = _dtype(self.dequant_config.get("output_dtype"), torch.float32)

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

        self._validate_quant_config("activation", self.activation_quant, self.activation_mode, self.activation_granularity, self.activation_quant_dtype)
        self._validate_quant_config("weight", self.weight_quant, self.weight_mode, self.weight_granularity, self.weight_quant_dtype)
        if self.output_dtype in INT_DTYPES:
            self._validate_integer_range("requant.output_dtype", self.output_dtype, self.output_quant_min, self.output_quant_max)

    def _validate_quant_config(self, name: str, quant: dict, mode: str, granularity: str, quant_dtype: torch.dtype) -> None:
        if mode not in ("static", "dynamic"):
            raise ValueError(f"Unsupported {name}.quant.mode: {mode}")
        if granularity not in ("per_tensor", "per_channel"):
            raise ValueError(f"Unsupported {name}.quant.granularity: {granularity}")
        policy = str(quant.get("zero_point_policy", "symmetric")).lower()
        if policy not in ("symmetric", "asymmetric"):
            raise ValueError(f"Unsupported {name}.quant.zero_point_policy: {policy}")
        if quant_dtype not in INT_DTYPES:
            raise ValueError(f"Unsupported {name}.quant.dtype: {quant.get('dtype')}")
        self._validate_integer_range(f"{name}.quant.dtype", quant_dtype, int(quant.get("quant_min", -128)), int(quant.get("quant_max", 127)))

    def _validate_integer_range(self, name: str, dtype: torch.dtype, quant_min: int, quant_max: int) -> None:
        info = torch.iinfo(dtype)
        if quant_min < info.min or quant_max > info.max:
            raise ValueError(f"{name} range [{quant_min}, {quant_max}] exceeds {dtype} range [{info.min}, {info.max}]")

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
            return scale, zero_point

        if policy == "symmetric":
            return symmetric_scale(min_val, max_val, quant_min, quant_max).to(device), torch.zeros_like(min_val, device=device)

        eps = torch.tensor(torch.finfo(torch.float32).eps, device=device)
        scale = torch.clamp((max_val - min_val).to(device) / float(quant_max - quant_min), min=eps)
        zero_point = torch.clamp(torch.round(quant_min - min_val.to(device) / scale), quant_min, quant_max)
        return scale, zero_point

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
        quant_dtype: torch.dtype,
        zero_point_dtype: torch.dtype,
    ) -> torch.Tensor:
        compute = x.float()
        scale = scale.to(device=x.device, dtype=scale_dtype).to(dtype=compute.dtype)
        zero_point = zero_point.to(device=x.device, dtype=zero_point_dtype).to(dtype=compute.dtype)
        q = torch.clamp(torch.round(compute / scale) + zero_point, quant_min, quant_max).to(quant_dtype)
        return ((q.float() - zero_point) * scale).to(dtype=x.dtype if x.dtype in FLOAT_DTYPES else torch.float32)

    def _quantize_to_int(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        zero_point: torch.Tensor,
        quant_min: int,
        quant_max: int,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        zp = zero_point.to(device=x.device, dtype=self.output_zero_point_dtype).float()
        q = torch.clamp(
            torch.round(x.float() / scale.to(device=x.device)) + zp,
            quant_min,
            quant_max,
        )
        return q.to(output_dtype)

    def _prepare_activation(self, x: torch.Tensor) -> torch.Tensor:
        x = _cast_to_dtype(x, self.activation_source_dtype)
        if self.pre_float_cast.get("enabled", False):
            x = _cast_to_dtype(x, _dtype(self.pre_float_cast.get("dtype"), x.dtype), self.pre_float_cast.get("rounding"))
        return x

    def _quant_activation(self, x: torch.Tensor) -> torch.Tensor:
        if not self.activation_enabled:
            return x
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
                self.activation_quant_dtype,
                self.activation_zero_point_dtype,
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
            self.activation_quant_dtype,
            self.activation_zero_point_dtype,
        )

    def _quant_weight(self) -> torch.Tensor:
        if not self.weight_enabled:
            return self.weight
        w = _cast_to_dtype(self.weight, self.weight_source_dtype)
        if self.prequantized_weight and self.weight_quant.get("scale") is not None:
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
            return ((w.float() - zero_point.to(w.device)) * scale.to(w.device)).to(self.weight_source_dtype if self.weight_source_dtype in FLOAT_DTYPES else torch.float32)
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
                self.weight_quant_dtype,
                self.weight_zero_point_dtype,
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
            self.weight_quant_dtype,
            self.weight_zero_point_dtype,
        )

    def _apply_bias(self, y: torch.Tensor) -> torch.Tensor:
        if not self.bias_enabled or self.bias is None:
            return y
        bias = _cast_to_dtype(self.bias, self.bias_dtype).to(device=y.device, dtype=y.dtype)
        if isinstance(self, nn.Conv2d):
            bias = bias.reshape(1, -1, *([1] * (y.dim() - 2)))
        return y + bias

    def _apply_epilogue(self, y: torch.Tensor) -> torch.Tensor:
        return y

    def _apply_requant_dequant(self, y: torch.Tensor) -> torch.Tensor:
        if not self.requant_enabled:
            return _cast_to_dtype(y, self.dequant_dtype) if self.dequant_enabled else y
        if self.calibrating:
            self.output_observer(y)
            return _cast_to_dtype(y, self.dequant_dtype) if self.dequant_enabled else y
        q = self._quantize_to_int(
            y,
            self.output_scale,
            self.output_zero_point,
            self.output_quant_min,
            self.output_quant_max,
            self.output_dtype,
        )
        if not self.dequant_enabled:
            return q
        deq = (q.float() - self.output_zero_point.to(device=q.device)) * self.output_scale.to(device=q.device)
        return _cast_to_dtype(deq, self.dequant_dtype)

    def _native_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_floating_point() and x.dtype != self.weight.dtype:
            return x.to(dtype=self.weight.dtype)
        return x

    def freeze_quant(self) -> None:
        self.weight_observer(_cast_to_dtype(self.weight, self.weight_source_dtype))
        self.activation_scale, self.activation_zero_point = self._quant_params(
            self.activation_observer.min_val,
            self.activation_observer.max_val,
            self.activation_quant_min,
            self.activation_quant_max,
            self.activation_zero_point_policy,
            self.activation_quant.get("scale"),
            self.activation_quant.get("zero_point"),
            self.activation_scale.device,
        )
        self.weight_scale, self.weight_zero_point = self._quant_params(
            self.weight_observer.min_val,
            self.weight_observer.max_val,
            self.weight_quant_min,
            self.weight_quant_max,
            self.weight_zero_point_policy,
            self.weight_quant.get("scale"),
            self.weight_quant.get("zero_point"),
            self.weight_scale.device,
        )
        if self.requant_enabled:
            self.output_scale, self.output_zero_point = self._quant_params(
                self.output_observer.min_val,
                self.output_observer.max_val,
                self.output_quant_min,
                self.output_quant_max,
                self.output_zero_point_policy,
                self.requant_config.get("scale") or self.requant_config.get("output_scale"),
                self.requant_config.get("zero_point") or self.requant_config.get("output_zero_point"),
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
        q_w = self._quant_weight().to(device=q_x.device, dtype=q_x.dtype if q_x.dtype in FLOAT_DTYPES else torch.float32)
        q_x = q_x if q_x.dtype in FLOAT_DTYPES else q_x.float()
        y = F.conv2d(q_x, q_w, None, self.stride, self.padding, self.dilation, self.groups)
        y = self._apply_bias(y)
        y = self._apply_epilogue(y)
        return self._apply_requant_dequant(y)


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
        q_w = self._quant_weight().to(device=q_x.device, dtype=q_x.dtype if q_x.dtype in FLOAT_DTYPES else torch.float32)
        q_x = q_x if q_x.dtype in FLOAT_DTYPES else q_x.float()
        y = F.linear(q_x, q_w, None)
        y = self._apply_bias(y)
        y = self._apply_epilogue(y)
        return self._apply_requant_dequant(y)
