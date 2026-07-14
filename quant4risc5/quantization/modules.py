from dataclasses import dataclass
import inspect

import torch
import torch.nn.functional as F
from torch import nn

from .observers import HistogramObserver, MinMaxObserver, symmetric_scale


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


@dataclass
class BoundaryQuantState:
    observer: MinMaxObserver
    scale: torch.Tensor
    zero_point: torch.Tensor
    calibrating: bool = True


_BOUNDARY_STATES: dict[tuple, BoundaryQuantState] = {}
_BOUNDARY_REQUANT_ENABLED = True


def set_qtensor_boundary_requant(enabled: bool) -> None:
    global _BOUNDARY_REQUANT_ENABLED
    _BOUNDARY_REQUANT_ENABLED = enabled


def reset_qtensor_boundaries() -> None:
    _BOUNDARY_STATES.clear()


def _boundary_key(op: str) -> tuple:
    frame = inspect.currentframe()
    caller = frame.f_back.f_back if frame is not None and frame.f_back is not None else None
    if caller is None:
        return (op, "unknown", 0)
    return (op, caller.f_code.co_filename, caller.f_lineno)


def _get_boundary_state(key: tuple, device: torch.device) -> BoundaryQuantState:
    state = _BOUNDARY_STATES.get(key)
    if state is None:
        state = BoundaryQuantState(
            observer=MinMaxObserver("per_tensor", -1),
            scale=torch.ones(1, device=device, dtype=torch.float32),
            zero_point=torch.zeros(1, device=device, dtype=torch.float32),
        )
        _BOUNDARY_STATES[key] = state
    return state


def _quantize_with_params(x: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, quant_min: int = -128, quant_max: int = 127) -> "QTensor":
    scale = scale.to(device=x.device).float()
    zero_point = zero_point.to(device=x.device).float()
    q = torch.clamp(torch.round(x.float() / scale) + zero_point, quant_min, quant_max).to(torch.int8)
    return QTensor(q=q, scale=scale, zero_point=zero_point)


def quantize_qtensor_boundary(key: tuple, x: torch.Tensor, quant_min: int = -128, quant_max: int = 127) -> "QTensor":
    state = _get_boundary_state(key, x.device)
    if state.calibrating:
        state.observer(x)
        state.scale = symmetric_scale(state.observer.min_val, state.observer.max_val, quant_min, quant_max).to(device=x.device)
        state.zero_point = torch.zeros_like(state.scale, device=x.device)
    return _quantize_with_params(x, state.scale, state.zero_point, quant_min, quant_max)


def freeze_qtensor_boundaries() -> None:
    for state in _BOUNDARY_STATES.values():
        state.scale = symmetric_scale(state.observer.min_val, state.observer.max_val, -128, 127)
        state.zero_point = torch.zeros_like(state.scale)
        state.calibrating = False


@dataclass
class QTensor:
    q: torch.Tensor
    scale: torch.Tensor
    zero_point: torch.Tensor
    dequant_dtype: torch.dtype = torch.float32

    def dequantize(self) -> torch.Tensor:
        value = (self.q.float() - self.zero_point.to(device=self.q.device).float()) * self.scale.to(device=self.q.device).float()
        return value.to(self.dequant_dtype)

    def _quantize_like(self, x: torch.Tensor) -> "QTensor":
        return _quantize_with_params(x, self.scale, self.zero_point)

    def chunk(self, chunks: int, dim: int = 0):
        return tuple(QTensor(q=item, scale=self.scale, zero_point=self.zero_point, dequant_dtype=self.dequant_dtype) for item in self.q.chunk(chunks, dim))

    def split(self, split_size_or_sections, dim: int = 0):
        return tuple(QTensor(q=item, scale=self.scale, zero_point=self.zero_point, dequant_dtype=self.dequant_dtype) for item in self.q.split(split_size_or_sections, dim))

    def view(self, *shape):
        return QTensor(q=self.q.view(*shape), scale=self.scale, zero_point=self.zero_point, dequant_dtype=self.dequant_dtype)

    def reshape(self, *shape):
        return QTensor(q=self.q.reshape(*shape), scale=self.scale, zero_point=self.zero_point, dequant_dtype=self.dequant_dtype)

    def sigmoid(self):
        return self.dequantize().sigmoid()

    def __add__(self, other):
        other_value = other.dequantize() if isinstance(other, QTensor) else other
        return (self.dequantize() + other_value).to(self.dequant_dtype)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        if isinstance(other, QTensor):
            other = other.dequantize()
        return (self.dequantize() * other).to(self.dequant_dtype)

    def __rmul__(self, other):
        return self.__mul__(other)

    @property
    def shape(self):
        return self.q.shape

    @property
    def device(self):
        return self.q.device

    @property
    def dtype(self):
        return self.q.dtype

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.cat:
            tensors = args[0]
            first = next((item for item in tensors if isinstance(item, QTensor)), None)
            if first is None:
                return func(*args, **kwargs)
            real_tensors = [item.dequantize() if isinstance(item, QTensor) else item for item in tensors]
            if not _BOUNDARY_REQUANT_ENABLED:
                return first._quantize_like(func(real_tensors, **kwargs))
            return quantize_qtensor_boundary(_boundary_key("cat"), func(real_tensors, **kwargs))
        return NotImplemented


def dequantize_qtensor(x):
    if isinstance(x, QTensor):
        return x.dequantize()
    if isinstance(x, tuple):
        return tuple(dequantize_qtensor(item) for item in x)
    if isinstance(x, list):
        return [dequantize_qtensor(item) for item in x]
    if isinstance(x, dict):
        return {key: dequantize_qtensor(value) for key, value in x.items()}
    return x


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
        self.activation_calibration = activation.get("calibration", {}) or {}
        self.pre_float_cast = activation.get("pre_float_cast", {}) or {}
        self.bias_config = config.get("bias", {}) or {}
        self.compute_config = config.get("compute", {}) or {}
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
        self.accumulator_dtype = _dtype(self.compute_config.get("accumulator_dtype"), torch.float32)
        self.float_cast_config = self.compute_config.get("float_cast", {}) or {}
        self.float_cast_enabled = bool(self.float_cast_config.get("enabled", True))
        self.float_cast_dtype = _dtype(self.float_cast_config.get("output_dtype"), self.bias_dtype)
        self.epilogue_activation = str(self.epilogue_config.get("activation", "none")).lower()
        self.epilogue_fuse_bias = bool(self.epilogue_config.get("fuse_bias", True))
        self.requant_enabled = bool(self.requant_config.get("enable", self.requant_config.get("enabled", False)))
        self.quant_active = self.activation_enabled or self.weight_enabled or self.requant_enabled
        self.output_dtype = _dtype(self.requant_config.get("output_dtype"), torch.int8)
        self.output_quant_min = int(self.requant_config.get("quant_min", self.activation_quant_min))
        self.output_quant_max = int(self.requant_config.get("quant_max", self.activation_quant_max))
        self.output_zero_point_policy = str(self.requant_config.get("zero_point_policy", "symmetric")).lower()
        self.output_zero_point_dtype = _zero_point_dtype(self.requant_config)
        self.dequant_enabled = bool(self.dequant_config.get("enabled", True))
        self.dequant_dtype = _dtype(self.dequant_config.get("output_dtype"), torch.float32)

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

        self._validate_quant_config("activation", self.activation_quant, self.activation_mode, self.activation_granularity, self.activation_quant_dtype)
        self._validate_quant_config("weight", self.weight_quant, self.weight_mode, self.weight_granularity, self.weight_quant_dtype)
        if self.output_dtype in INT_DTYPES:
            self._validate_integer_range("requant.output_dtype", self.output_dtype, self.output_quant_min, self.output_quant_max)
        self._validate_compute_config()

    def _validate_compute_config(self) -> None:
        if self.accumulator_dtype not in (torch.float32, torch.int32):
            raise ValueError("compute.accumulator_dtype must be fp32 or int32")
        sixteen_bit_dtypes = {
            dtype
            for dtype in (self.bias_dtype, self.float_cast_dtype, self.dequant_dtype)
            if dtype in (torch.float16, torch.bfloat16)
        }
        if len(sixteen_bit_dtypes) > 1:
            raise ValueError("All 16-bit data in one quantized operator must use either fp16 or bf16")
        if self.epilogue_activation not in ("none", "relu", "relu6"):
            raise ValueError(f"Unsupported epilogue.activation: {self.epilogue_activation}")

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

    def _output_quant_params(self, y_real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._quant_params(
            self.output_observer.min_val,
            self.output_observer.max_val,
            self.output_quant_min,
            self.output_quant_max,
            self.output_zero_point_policy,
            self.requant_config.get("scale") or self.requant_config.get("output_scale"),
            self.requant_config.get("zero_point") or self.requant_config.get("output_zero_point"),
            y_real.device,
        )

    def _quantize_input_tensor(self, x: torch.Tensor) -> QTensor:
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
        else:
            if self.calibrating:
                self.activation_observer(x)
                min_val, max_val = self._activation_range(x.device)
                scale, zero_point = self._quant_params(
                    min_val,
                    max_val,
                    self.activation_quant_min,
                    self.activation_quant_max,
                    self.activation_zero_point_policy,
                    self.activation_quant.get("scale"),
                    self.activation_quant.get("zero_point"),
                    x.device,
                )
            else:
                scale, zero_point = self.activation_scale, self.activation_zero_point
        q = torch.clamp(torch.round(x.float() / scale.to(device=x.device).float()) + zero_point.to(device=x.device).float(), self.activation_quant_min, self.activation_quant_max).to(self.activation_quant_dtype)
        return QTensor(q=q, scale=scale.to(device=x.device), zero_point=zero_point.to(device=x.device), dequant_dtype=self.float_cast_dtype)

    def _quantized_weight_tensor(self, device: torch.device) -> QTensor:
        w = _cast_to_dtype(self.weight, self.weight_source_dtype)
        if self.weight_mode == "dynamic" or self.calibrating:
            if self.calibrating:
                self.weight_observer(w)
                scale, zero_point = self._quant_params(
                    self.weight_observer.min_val,
                    self.weight_observer.max_val,
                    self.weight_quant_min,
                    self.weight_quant_max,
                    self.weight_zero_point_policy,
                    self.weight_quant.get("scale"),
                    self.weight_quant.get("zero_point"),
                    w.device,
                )
            else:
                scale, zero_point = self._dynamic_params(
                    w,
                    self.weight_quant,
                    self.weight_granularity,
                    self.weight_axis,
                    self.weight_quant_min,
                    self.weight_quant_max,
                    self.weight_zero_point_policy,
                )
        else:
            scale, zero_point = self.weight_scale, self.weight_zero_point
        scale = scale.to(device=device)
        zero_point = zero_point.to(device=device)
        q = torch.clamp(torch.round(w.to(device=device).float() / scale.float()) + zero_point.float(), self.weight_quant_min, self.weight_quant_max).to(self.weight_quant_dtype)
        return QTensor(q=q, scale=scale, zero_point=zero_point, dequant_dtype=self.float_cast_dtype)

    def _as_qtensor_input(self, x: torch.Tensor | QTensor) -> QTensor:
        if isinstance(x, QTensor):
            return x
        return self._quantize_input_tensor(x)

    def _dequantize_accumulator(self, acc: torch.Tensor, x_q: QTensor, w_q: QTensor, output_shape: tuple[int, ...]) -> torch.Tensor:
        w_scale = w_q.scale.to(device=acc.device).float()
        if w_scale.numel() > 1:
            w_scale_view = w_scale.reshape(1, -1, *([1] * (len(output_shape) - 2)))
        else:
            w_scale_view = w_scale.reshape(1)
        acc_scale = x_q.scale.to(device=acc.device).float() * w_scale_view
        y_real = acc * acc_scale
        return self._apply_float_cast(y_real)

    def _requantize_qtensor(self, y_real: torch.Tensor) -> QTensor:
        if self.calibrating:
            self.output_observer(y_real)
            y_scale, y_zero_point = self._output_quant_params(y_real)
        else:
            y_scale, y_zero_point = self.output_scale.to(device=y_real.device), self.output_zero_point.to(device=y_real.device)
        y_scale = y_scale.to(device=y_real.device).float()
        y_zero_point = y_zero_point.to(device=y_real.device).float()
        q = torch.clamp(torch.round(y_real.float() / y_scale) + y_zero_point, self.output_quant_min, self.output_quant_max).to(self.output_dtype)
        return QTensor(q=q, scale=y_scale, zero_point=y_zero_point, dequant_dtype=self.dequant_dtype)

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
        if not self.epilogue_fuse_bias or not self.bias_enabled or self.bias is None:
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

    def _finish_integer_path(self, acc: torch.Tensor, x_q: QTensor, w_q: QTensor) -> torch.Tensor | QTensor:
        y = self._dequantize_accumulator(acc, x_q, w_q, tuple(acc.shape))
        y = self._apply_bias(y)
        y = self._apply_epilogue(y)
        if self.requant_enabled:
            output = self._requantize_qtensor(y)
            return output.dequantize() if self.dequant_enabled else output
        return _cast_to_dtype(y, self.dequant_dtype) if self.dequant_enabled else y

    def _finish_w8a16_path(self, x: torch.Tensor, linear_or_conv) -> torch.Tensor | QTensor:
        activation = self._prepare_activation(x)
        weight = self._quant_weight()
        compute_dtype = self.float_cast_dtype if self.float_cast_dtype in (torch.float16, torch.bfloat16) else torch.float32
        y = linear_or_conv(activation.to(compute_dtype), weight.to(compute_dtype)).float()
        y = self._apply_float_cast(y)
        y = self._apply_bias(y)
        y = self._apply_epilogue(y)
        if self.requant_enabled:
            output = self._requantize_qtensor(y)
            return output.dequantize() if self.dequant_enabled else output
        return _cast_to_dtype(y, self.dequant_dtype) if self.dequant_enabled else y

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
            self.weight_observer(_cast_to_dtype(self.weight, self.weight_source_dtype))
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
        if self.activation_enabled and self.weight_enabled and not self.dequant_enabled:
            x_q = self._as_qtensor_input(x)
            w_q = self._quantized_weight_tensor(x_q.q.device)
            x_int = x_q.q.float() - x_q.zero_point.to(device=x_q.q.device).float()
            w_int = w_q.q.float() - w_q.zero_point.to(device=x_q.q.device).float()
            acc = F.conv2d(x_int, w_int, None, self.stride, self.padding, self.dilation, self.groups)
            return self._finish_integer_path(acc, x_q, w_q)
        if not self.activation_enabled and self.weight_enabled:
            return self._finish_w8a16_path(
                x,
                lambda activation, weight: F.conv2d(activation, weight, None, self.stride, self.padding, self.dilation, self.groups),
            )
        q_x = self._quant_activation(x)
        q_w = self._quant_weight().to(device=q_x.device, dtype=q_x.dtype if q_x.dtype in FLOAT_DTYPES else torch.float32)
        q_x = q_x if q_x.dtype in FLOAT_DTYPES else q_x.float()
        y = F.conv2d(q_x, q_w, None, self.stride, self.padding, self.dilation, self.groups)
        y = self._apply_float_cast(y)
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
        if self.activation_enabled and self.weight_enabled and not self.dequant_enabled:
            x_q = self._as_qtensor_input(x)
            w_q = self._quantized_weight_tensor(x_q.q.device)
            x_int = x_q.q.float() - x_q.zero_point.to(device=x_q.q.device).float()
            w_int = w_q.q.float() - w_q.zero_point.to(device=x_q.q.device).float()
            acc = F.linear(x_int, w_int, None)
            return self._finish_integer_path(acc, x_q, w_q)
        if not self.activation_enabled and self.weight_enabled:
            return self._finish_w8a16_path(x, lambda activation, weight: F.linear(activation, weight, None))
        q_x = self._quant_activation(x)
        q_w = self._quant_weight().to(device=q_x.device, dtype=q_x.dtype if q_x.dtype in FLOAT_DTYPES else torch.float32)
        q_x = q_x if q_x.dtype in FLOAT_DTYPES else q_x.float()
        y = F.linear(q_x, q_w, None)
        y = self._apply_float_cast(y)
        y = self._apply_bias(y)
        y = self._apply_epilogue(y)
        return self._apply_requant_dequant(y)
