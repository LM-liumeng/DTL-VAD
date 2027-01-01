"""Cross-video multiscale supervision with normal reference discounting (Eqs. 5-6)."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np
import torch
from torch.nn import functional as F


def _multiscale_windows(x_unit: torch.Tensor, scales: Sequence[int]) -> list[torch.Tensor]:
    n, t, d = x_unit.shape
    return [
        F.normalize(x_unit.reshape(n, t // w, w, d).mean(dim=2), dim=-1)
        for w in scales
    ]


@torch.no_grad()
def build_cross_video_targets(
    features: torch.Tensor,
    labels: np.ndarray,
    groups: Sequence[str],
    *,
    num_peers: int = 6,
    scales: Sequence[int] = (1, 4, 16),
    tau: float = 0.04,
    use_normal_reference: bool = True,
    seed: int = 11,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Build temporal target distributions ``q`` for anomalous training videos.

    Each anomalous training video is matched against ``num_peers`` same-class recordings
    from disjoint source groups across nonoverlapping windows of length ``scales``.
    When ``use_normal_reference`` is True, matches that also appear in the closest
    cross-recording normal reference videos are discounted via Eq. (5) and Eq. (6).

    Args:
        features: Training clip features of shape ``[N, T, D]``.
        labels: Integer class labels of shape ``[N]`` (0 = Normal, >0 = seen anomaly class).
        groups: Source recording identifier per video (length ``N``).
        num_peers: Number of same-class support recordings per anchor video (default 6).
        scales: Nonoverlapping temporal window lengths (default ``(1, 4, 16)``).
        tau: Bidirectional softmax temperature (default 0.04).
        use_normal_reference: Whether to apply Eq. (5) normal-reference discounting.
        seed: Random seed for support-recording selection.

    Returns:
        Tuple ``(targets, stats)`` where ``targets`` has shape ``[N, T]`` (rows sum to 1
        when positive mass exists, else all zeros) and ``stats`` logs diagnostic rates.
    """
    device = features.device
    n, t, _ = features.shape
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups)
    x_unit = F.normalize(features.float(), dim=-1)

    neg_idx = np.flatnonzero(y == 0)
    pos_idx = np.flatnonzero(y > 0)
    if len(neg_idx) == 0 or len(pos_idx) == 0:
        raise ValueError("Training set must contain both normal and anomalous videos")

    # Select closest normal reference from a different recording for every video
    scene = F.normalize(x_unit.mean(dim=1), dim=-1)
    sim_to_neg = scene @ scene[neg_idx].T
    same_group = torch.as_tensor(g[:, None] == g[neg_idx][None], device=device)
    sim_to_neg = sim_to_neg.masked_fill(same_group, -10.0)
    normal_ref = neg_idx[sim_to_neg.argmax(dim=1).cpu().numpy()]

    rng = np.random.default_rng(seed)
    anchors: list[int] = []
    supports: list[int] = []
    for i in pos_idx:
        pool = np.flatnonzero((y == y[i]) & (g != g[i]))
        if len(pool) == 0:
            continue
        unique_groups = np.unique(g[pool])
        chosen_groups = rng.choice(
            unique_groups, size=num_peers, replace=len(unique_groups) < num_peers
        )
        for cg in chosen_groups:
            candidates = pool[g[pool] == cg]
            anchors.append(int(i))
            supports.append(int(rng.choice(candidates)))

    targets = torch.zeros(n, t, device=device, dtype=torch.float32)
    if not anchors:
        return targets, {"zero_pair_scale_ratio": 1.0, "nonzero_video_ratio": 0.0}

    ai = np.asarray(anchors, dtype=np.int64)
    bi = np.asarray(supports, dtype=np.int64)
    votes = torch.zeros(len(ai), t, device=device, dtype=torch.float32)

    total_pair_scales = 0
    zero_pair_scales = 0
    for v_scale in _multiscale_windows(x_unit, scales):
        width = t // v_scale.shape[1]
        for start in range(0, len(ai), 128):
            sl = slice(start, start + 128)
            a, b = ai[sl], bi[sl]
            same = v_scale[a] @ v_scale[b].transpose(1, 2)
            dual = (same / tau).softmax(dim=1) * (same / tau).softmax(dim=2)
            if use_normal_reference:
                bg_b = (v_scale[a] @ v_scale[normal_ref[b]].transpose(1, 2)).amax(dim=2, keepdim=True)
                bg_a = (v_scale[normal_ref[a]] @ v_scale[b].transpose(1, 2)).amax(dim=1, keepdim=True)
                margin = (same - torch.maximum(bg_a, bg_b)).relu()
                weights = dual * margin
            else:
                weights = dual

            row_mass = weights.sum(dim=2)
            pair_totals = row_mass.sum(dim=1, keepdim=True)
            total_pair_scales += len(a)
            zero_pair_scales += int((pair_totals <= 1e-8).sum().item())
            norm_mass = torch.where(
                pair_totals > 1e-8,
                row_mass / pair_totals.clamp_min(1e-8),
                torch.zeros_like(row_mass),
            )
            votes[sl] += norm_mass.repeat_interleave(width, dim=1) / width

    # Aggregate votes across support peers for each anchor video
    anchor_counts = Counter(anchors)
    for idx_v in pos_idx:
        if idx_v not in anchor_counts:
            continue
        mask = ai == idx_v
        summed = votes[mask].sum(dim=0)
        total = summed.sum()
        if total > 1e-8:
            targets[idx_v] = summed / total

    nonzero_videos = int((targets[pos_idx].sum(dim=1) > 1e-8).sum().item())
    stats = {
        "zero_pair_scale_ratio": zero_pair_scales / max(total_pair_scales, 1),
        "nonzero_video_ratio": nonzero_videos / max(len(pos_idx), 1),
    }
    return targets, stats
