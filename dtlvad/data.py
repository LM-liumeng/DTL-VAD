"""Feature sampling, 5-view inference windows, frame projection, and source-disjoint splits."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


@dataclass
class VideoRecord:
    """Metadata for a single video feature file."""

    name: str
    feature_path: Path
    class_id: int
    split: str  # "train" or "test"
    group: str
    intervals: list[list[int]]  # Frame-level [start, end) anomaly intervals (empty for normal)


def sample_train_bins(features: np.ndarray, num_bins: int = 64) -> np.ndarray:
    """Sample bin centers during training (offset 0.5 per equal temporal bin)."""
    length = len(features)
    idx = ((np.arange(num_bins) + 0.5) * length / num_bins).astype(np.int64)
    idx = np.clip(idx, 0, length - 1)
    return features[idx].astype(np.float32)


def sample_five_views(features: np.ndarray, num_bins: int = 64) -> np.ndarray:
    """Sample five evenly spaced temporal views at bin offsets 0.1, 0.3, 0.5, 0.7, 0.9."""
    length = len(features)
    idx = ((2 * np.arange(num_bins * 5) + 1) * length // (num_bins * 10)).reshape(num_bins, 5).T
    idx = np.clip(idx, 0, length - 1)
    return features[idx].astype(np.float32)  # [5, 64, D]


def project_bins_to_snippets(bin_scores: np.ndarray, num_snippets: int) -> np.ndarray:
    """Map 64-bin scores back to original snippet timeline via nearest center-view bin."""
    num_bins = len(bin_scores)
    centers = ((np.arange(num_bins) + 0.5) * num_snippets / num_bins).astype(np.int64)
    nearest = np.abs(np.arange(num_snippets)[:, None] - centers[None, :]).argmin(axis=1)
    return bin_scores[nearest]


def snippet_scores_to_frames(
    snippet_scores: np.ndarray, num_frames: int, stride: int = 16
) -> np.ndarray:
    """Expand 16-frame snippet scores to per-frame scores."""
    frames = np.repeat(snippet_scores, stride)
    if len(frames) >= num_frames:
        return frames[:num_frames]
    pad = np.full(num_frames - len(frames), snippet_scores[-1], dtype=snippet_scores.dtype)
    return np.concatenate([frames, pad])


def load_manifest(manifest_path: str | Path, feature_root: str | Path | None = None) -> list[VideoRecord]:
    """Load a JSON manifest of videos.

    Expected JSON format: list of objects with keys
    ``name``, ``feature_path``, ``class_id``, ``split`` ("train" or "test"),
    ``group`` (source recording ID), and optional ``intervals`` (list of ``[start, end]`` frames).
    """
    manifest_path = Path(manifest_path)
    root = Path(feature_root) if feature_root is not None else manifest_path.parent
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    records: list[VideoRecord] = []
    for row in raw:
        fpath = Path(row["feature_path"])
        if not fpath.is_absolute():
            fpath = root / fpath
        records.append(
            VideoRecord(
                name=row["name"],
                feature_path=fpath,
                class_id=int(row["class_id"]),
                split=row["split"],
                group=row.get("group", row["name"]),
                intervals=row.get("intervals", []),
            )
        )
    return records


def load_feature_tensors(
    records: Sequence[VideoRecord], *, num_bins: int = 64, five_views: bool = False
) -> tuple[torch.Tensor, np.ndarray, list[str]]:
    """Load CLIP snippet .npy files into a stacked training or 5-view test tensor."""
    arrays = []
    labels = []
    groups = []
    for rec in records:
        feat = np.load(rec.feature_path, allow_pickle=False)
        if feat.ndim != 2:
            raise ValueError(f"Expected 2D [T_raw, D] feature array in {rec.feature_path}")
        sampled = sample_five_views(feat, num_bins) if five_views else sample_train_bins(feat, num_bins)
        arrays.append(sampled)
        labels.append(rec.class_id)
        groups.append(rec.group)
    return (
        torch.from_numpy(np.stack(arrays, axis=0)),
        np.asarray(labels, dtype=np.int64),
        groups,
    )


def recording_disjoint_folds(records: Sequence[VideoRecord]) -> list[tuple[list[int], list[int]]]:
    """Build two source-recording-disjoint folds (used for XD-Violence source-disjoint protocol).

    Test clips are partitioned deterministically into two folds by hashing their source
    recording ID; for each fold, all training clips sharing a source recording with that
    fold's test clips are excluded from training.
    """
    folds: list[tuple[list[int], list[int]]] = []
    for fold_id in (0, 1):
        test_idx = [
            i
            for i, r in enumerate(records)
            if r.split == "test"
            and (int(hashlib.sha256(r.group.encode("utf-8")).hexdigest(), 16) % 2 == fold_id)
        ]
        held_out_groups = {records[i].group for i in test_idx}
        train_idx = [
            i
            for i, r in enumerate(records)
            if r.split == "train" and r.group not in held_out_groups
        ]
        folds.append((train_idx, test_idx))
    return folds
