from collections import Counter

import numpy as np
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


class HistogramObserver(nn.Module):
    """Histogram observer for per-tensor PTQ activation calibration."""

    def __init__(
        self,
        num_bins: int = 2048,
        method: str = "percentile",
        percentile: float = 99.99,
        start_bin: int = 128,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.num_bins = int(num_bins)
        self.method = str(method).lower()
        self.percentile = float(percentile)
        self.start_bin = int(start_bin)
        self.stride = int(stride)
        self.hist: np.ndarray | None = None
        self.bin_edges: np.ndarray | None = None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> None:
        values = x.detach().float().abs().cpu().numpy().reshape(-1)
        if values.size == 0:
            return
        if self.hist is None or self.bin_edges is None:
            self.hist, self.bin_edges = np.histogram(values, bins=self.num_bins)
            return

        max_value = float(values.max())
        if max_value > float(self.bin_edges[-1]):
            width = self.bin_edges[1] - self.bin_edges[0]
            new_edges = np.arange(self.bin_edges[-1] + width, max_value + width, width)
            self.bin_edges = np.hstack((self.bin_edges, new_edges))
        hist, self.bin_edges = np.histogram(values, bins=self.bin_edges)
        hist[: len(self.hist)] += self.hist
        self.hist = hist

    def amax(self, num_bits: int = 8, unsigned: bool = False) -> torch.Tensor:
        if self.hist is None or self.bin_edges is None:
            return torch.tensor(float("inf"), dtype=torch.float32)
        if self.method == "percentile":
            value = _compute_amax_percentile(self.hist, self.bin_edges, self.percentile)
        elif self.method == "mse":
            value = _compute_amax_mse(self.hist, self.bin_edges, num_bits, unsigned, self.stride, self.start_bin)
        elif self.method == "entropy":
            value = _compute_amax_entropy(self.hist, self.bin_edges, num_bits, unsigned, self.stride, self.start_bin)
        else:
            raise ValueError(f"Unsupported histogram calibration method: {self.method}")
        return torch.tensor(float(value), dtype=torch.float32)


def _compute_amax_percentile(hist: np.ndarray, bin_edges: np.ndarray, percentile: float) -> float:
    if percentile < 0 or percentile > 100:
        raise ValueError("percentile must be in [0, 100]")
    total = hist.sum()
    if total <= 0:
        return float(bin_edges[-1])
    cdf = np.cumsum(hist / total)
    idx = min(int(np.searchsorted(cdf, percentile / 100.0)), len(bin_edges) - 1)
    return float(bin_edges[idx])


def _compute_amax_mse(
    hist: np.ndarray,
    bin_edges: np.ndarray,
    num_bits: int,
    unsigned: bool,
    stride: int,
    start_bin: int,
) -> float:
    counts = torch.from_numpy(hist.copy()).float()
    edges = torch.from_numpy(bin_edges.copy()).float()
    centers = (edges[1:] + edges[:-1]) / 2
    if len(centers) <= start_bin:
        return float(bin_edges[-1])
    levels = float((1 << (num_bits - 1 + int(unsigned))) - 1)
    best_mse = None
    best_amax = centers[-1]
    for idx in range(start_bin, len(centers), max(stride, 1)):
        amax = centers[idx].clamp_min(torch.finfo(torch.float32).eps)
        quantized = torch.clamp(torch.round(centers / amax * levels), -levels if not unsigned else 0, levels) * amax / levels
        mse = ((quantized - centers) ** 2 * counts).mean()
        if best_mse is None or mse < best_mse:
            best_mse = mse
            best_amax = amax
    return float(best_amax.item())


def _compute_amax_entropy(
    hist: np.ndarray,
    bin_edges: np.ndarray,
    num_bits: int,
    unsigned: bool,
    stride: int,
    start_bin: int,
) -> float:
    bins = hist.astype(np.float64).copy()
    if len(bins) <= start_bin:
        return float(bin_edges[-1])
    if len(bins) > 1:
        bins[0] = bins[1]
    total = np.sum(bins)
    if total <= 0:
        return float(bin_edges[-1])
    quant_bins = 1 << (num_bits - 1 + int(unsigned))
    best_divergence = None
    best_idx = len(bins) - 1
    for idx in range(start_bin, len(bins) + 1, max(stride, 1)):
        digitized = np.digitize(range(idx), np.linspace(0, idx, num=quant_bins + 1)) - 1
        digitized[bins[:idx] == 0] = -1
        quantized = np.zeros(quant_bins, dtype=np.float64)
        for bin_idx, quant_idx in enumerate(digitized):
            if quant_idx != -1:
                quantized[quant_idx] += bins[bin_idx]
        counts = Counter(digitized)
        for quant_idx, count in counts.items():
            if quant_idx != -1 and count:
                quantized[quant_idx] /= count
        candidate = np.zeros(idx, dtype=np.float64)
        for bin_idx, quant_idx in enumerate(digitized):
            if quant_idx != -1:
                candidate[bin_idx] = quantized[quant_idx]
        reference = np.array(bins[:idx], dtype=np.float64)
        reference[-1] += np.sum(bins[idx:])
        candidate_sum = np.sum(candidate)
        reference_sum = np.sum(reference)
        if candidate_sum == 0 or reference_sum == 0:
            continue
        candidate /= candidate_sum
        reference /= reference_sum
        candidate = np.maximum(candidate, np.finfo(np.float64).eps)
        divergence = np.sum(reference * np.log(reference / candidate, where=reference > 0), where=reference > 0)
        if best_divergence is None or divergence <= best_divergence:
            best_divergence = divergence
            best_idx = idx
    edge_idx = min(best_idx, len(bin_edges) - 1)
    return float(bin_edges[edge_idx])
