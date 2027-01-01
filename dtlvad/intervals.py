"""Temporal blocks, interval flank contrast, and interval coverage marginalization."""

import torch
from torch import nn
from torch.nn import functional as F


class TemporalBlock(nn.Module):
    """Gated dilated temporal residual block used in the context encoder."""

    def __init__(self, width: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.f = nn.Sequential(
            nn.Conv1d(width, 2 * width, 3, padding=dilation, dilation=dilation),
            nn.GLU(dim=1),
            nn.Conv1d(width, width, 1),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.f(self.norm(x).transpose(1, 2))
        return x + y.transpose(1, 2)


def span_features(
    h: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute interior mean and interior-minus-flank contrasts for all contiguous intervals.

    Args:
        h: Joint evidence tensor of shape ``[B, T, C]``.
        starts: 1D start indices of candidate intervals (inclusive), shape ``[N]``.
        ends: 1D end indices of candidate intervals (inclusive), shape ``[N]``.

    Returns:
        Tuple ``(inner, inner - left_flank, inner - right_flank)``, each of shape ``[B, N, C]``.
    """
    width = ends - starts + 1
    prefix = F.pad(h.cumsum(dim=1), (0, 0, 1, 0))

    def total(i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        return prefix[:, j] - prefix[:, i]

    inner = total(starts, ends + 1) / width[:, None]
    margin = torch.div(width + 1, 2, rounding_mode="floor")
    left_start = (starts - margin).clamp_min(0)
    right_end = (ends + 1 + margin).clamp_max(h.shape[1])
    left = total(left_start, starts) / (starts - left_start).clamp_min(1)[:, None]
    right = total(ends + 1, right_end) / (right_end - ends - 1).clamp_min(1)[:, None]
    return inner, inner - left, inner - right


def interval_coverage(
    mass: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, steps: int
) -> torch.Tensor:
    """Marginalize interval probabilities over all intervals covering each snippet.

    Args:
        mass: Posterior interval probabilities ``P(J | c)`` of shape ``[B, N, C]``.
        starts: 1D inclusive start indices of intervals, shape ``[N]``.
        ends: 1D inclusive end indices of intervals, shape ``[N]``.
        steps: Temporal bin count ``T`` (default 64).

    Returns:
        Per-snippet, per-class coverage tensor of shape ``[B, T, C]``.
    """
    shape = (len(mass), steps + 1, mass.shape[-1])
    expand_idx = lambda idx: idx[None, :, None].expand_as(mass)
    delta = mass.new_zeros(shape).scatter_add(1, expand_idx(starts), mass)
    delta = delta.scatter_add(1, expand_idx(ends + 1), -mass)
    return delta.cumsum(1)[:, :-1]
