"""Evaluation metrics: pooled AUC/AP, within-video Macro AUC, and source-level bootstrap CIs."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def bin_frame_counts(
    num_snippets: int,
    intervals: Sequence[Sequence[int]],
    *,
    num_bins: int = 64,
    stride: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-bin positive and negative frame counts under nearest center-bin projection."""
    total_frames = num_snippets * stride
    gt = np.zeros(total_frames, dtype=np.bool_)
    for start, end in intervals:
        s = max(0, int(start))
        e = min(total_frames, int(end))
        if e > s:
            gt[s:e] = True

    centers = ((np.arange(num_bins) + 0.5) * num_snippets / num_bins).astype(np.int64)
    nearest_snip = np.abs(np.arange(num_snippets)[:, None] - centers[None, :]).argmin(axis=1)
    frame_bins = np.repeat(nearest_snip, stride)

    pos_counts = np.bincount(frame_bins, weights=gt.astype(np.float64), minlength=num_bins)
    neg_counts = np.bincount(frame_bins, weights=(~gt).astype(np.float64), minlength=num_bins)
    return pos_counts, neg_counts


def weighted_metric(
    scores: np.ndarray, pos_w: np.ndarray, neg_w: np.ndarray, *, use_ap: bool
) -> float:
    """Compute exact frame-level ROC-AUC or AP (%) from bin scores and positive/negative frame weights."""
    y_true = np.concatenate([np.ones(scores.size), np.zeros(scores.size)])
    y_score = np.concatenate([scores.ravel(), scores.ravel()])
    weights = np.concatenate([pos_w.ravel(), neg_w.ravel()])
    keep = weights > 0
    fn = average_precision_score if use_ap else roc_auc_score
    return float(100.0 * fn(y_true[keep], y_score[keep], sample_weight=weights[keep]))


def evaluate_predictions(
    scores: np.ndarray,
    labels: np.ndarray,
    pos_counts: np.ndarray,
    neg_counts: np.ndarray,
    seen_class_ids: Sequence[int],
    *,
    use_ap: bool = False,
) -> dict[str, dict[str, float]]:
    """Evaluate Seen, Unseen, All pooled metrics and within-video Macro AUC on unseen events.

    Args:
        scores: Predicted 64-bin anomaly scores of shape ``[N, 64]``.
        labels: Integer test labels of shape ``[N]`` (0 = Normal, >0 = anomaly class).
        pos_counts: Positive frame counts per bin, shape ``[N, 64]``.
        neg_counts: Negative frame counts per bin, shape ``[N, 64]``.
        seen_class_ids: Positive class IDs seen during training.
        use_ap: True for XD-Violence (AP), False for UCF-Crime (AUC).
    """
    y = np.asarray(labels, dtype=np.int64)
    seen_mask = (y > 0) & np.isin(y, list(seen_class_ids))
    unseen_mask = (y > 0) & ~seen_mask
    all_anom = y > 0

    results: dict[str, dict[str, float]] = {}
    for group_name, pos_mask in (("seen", seen_mask), ("unseen", unseen_mask), ("all", all_anom)):
        if not pos_mask.any():
            continue
        sel = pos_mask | (y == 0)
        pooled = weighted_metric(scores[sel], pos_counts[sel], neg_counts[sel], use_ap=use_ap)
        mixed_idx = np.flatnonzero(pos_mask & (pos_counts.sum(1) > 0) & (neg_counts.sum(1) > 0))
        macro_auc = (
            float(
                np.mean(
                    [
                        weighted_metric(scores[i], pos_counts[i], neg_counts[i], use_ap=False)
                        for i in mixed_idx
                    ]
                )
            )
            if len(mixed_idx) > 0
            else float("nan")
        )
        results[group_name] = {
            "pooled": pooled,
            "macro_auc": macro_auc,
            "n_anom": int(pos_mask.sum()),
            "n_mixed": int(len(mixed_idx)),
        }
    return results


def paired_bootstrap_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    labels: np.ndarray,
    pos_counts: np.ndarray,
    neg_counts: np.ndarray,
    groups: Sequence[str],
    positive_mask: np.ndarray,
    *,
    use_ap: bool = False,
    num_resamples: int = 500,
    seed: int = 171,
) -> dict[str, dict[str, float]]:
    """Compute paired differences (A - B) and 95% source-recording bootstrap CIs."""
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups)
    keep = positive_mask | (y == 0)
    mixed = positive_mask & (pos_counts.sum(1) > 0) & (neg_counts.sum(1) > 0)

    loc_a = np.array(
        [weighted_metric(scores_a[i], pos_counts[i], neg_counts[i], use_ap=False) for i in np.flatnonzero(mixed)]
    )
    loc_b = np.array(
        [weighted_metric(scores_b[i], pos_counts[i], neg_counts[i], use_ap=False) for i in np.flatnonzero(mixed)]
    )

    unique_groups, inv = np.unique(g[keep], return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(unique_groups), np.ones(len(unique_groups)) / len(unique_groups), num_resamples)
    weights_all = np.vstack([np.ones(len(unique_groups)), draws])[:, inv]
    weights_mixed = weights_all[:, mixed[keep]]

    pooled_diffs = []
    macro_diffs = []
    sa_keep, sb_keep = scores_a[keep], scores_b[keep]
    p_keep, n_keep = pos_counts[keep], neg_counts[keep]

    for row_idx in range(len(weights_all)):
        w_v = weights_all[row_idx][:, None]
        pa = weighted_metric(sa_keep, p_keep * w_v, n_keep * w_v, use_ap=use_ap)
        pb = weighted_metric(sb_keep, p_keep * w_v, n_keep * w_v, use_ap=use_ap)
        pooled_diffs.append(pa - pb)

        wm = weights_mixed[row_idx]
        if wm.sum() > 0:
            ma = float((wm @ loc_a) / wm.sum())
            mb = float((wm @ loc_b) / wm.sum())
            macro_diffs.append(ma - mb)
        else:
            macro_diffs.append(float("nan"))

    pooled_arr = np.asarray(pooled_diffs)
    macro_arr = np.asarray(macro_diffs)
    return {
        "pooled": {
            "diff": float(pooled_arr[0]),
            "ci_low": float(np.percentile(pooled_arr[1:], 2.5)),
            "ci_high": float(np.percentile(pooled_arr[1:], 97.5)),
        },
        "macro_auc": {
            "diff": float(macro_arr[0]),
            "ci_low": float(np.nanpercentile(macro_arr[1:], 2.5)),
            "ci_high": float(np.nanpercentile(macro_arr[1:], 97.5)),
        },
    }
