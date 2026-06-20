import torch
from torch import nn


class MinMaxObserver(nn.Module):
    """Min/max observer adapted from micronet for PTQ calibration."""

    def __init__(self, granularity: str = "per_tensor", axis: int = 0) -> None:
        super().__init__()
        self.granularity = granularity
        self.axis = axis
        self.register_buffer("min_val", torch.tensor(float("inf"), dtype=torch.float32))
        self.register_buffer("max_val", torch.tensor(float("-inf"), dtype=torch.float32))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> None:
        x = x.detach().float()
        if self.granularity == "per_channel":
            axis = self.axis if self.axis >= 0 else x.dim() + self.axis
            reduce_dims = [dim for dim in range(x.dim()) if dim != axis]
            min_val = x.amin(dim=reduce_dims, keepdim=True)
            max_val = x.amax(dim=reduce_dims, keepdim=True)
        else:
            min_val = x.min()
            max_val = x.max()

        if torch.isinf(self.min_val).any():
            self.min_val = min_val.to(self.min_val.device)
            self.max_val = max_val.to(self.max_val.device)
        else:
            self.min_val = torch.minimum(self.min_val, min_val.to(self.min_val.device))
            self.max_val = torch.maximum(self.max_val, max_val.to(self.max_val.device))


def symmetric_scale(min_val: torch.Tensor, max_val: torch.Tensor, quant_min: int, quant_max: int) -> torch.Tensor:
    quant_range = max(abs(quant_min), abs(quant_max))
    max_abs = torch.maximum(min_val.abs(), max_val.abs())
    eps = torch.tensor(torch.finfo(torch.float32).eps, device=max_abs.device)
    return torch.maximum(max_abs / float(quant_range), eps)
