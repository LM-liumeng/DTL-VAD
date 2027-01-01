"""DTL-VAD: Open-Vocabulary Video Anomaly Detection with Decoupled Temporal Localization."""

from .intervals import TemporalBlock, interval_coverage, span_features
from .matching import build_cross_video_targets
from .model import DTLVAD, SharedTemporalQuery, TemporalVisualMLP

__all__ = [
    "DTLVAD",
    "SharedTemporalQuery",
    "TemporalBlock",
    "TemporalVisualMLP",
    "build_cross_video_targets",
    "interval_coverage",
    "span_features",
]
