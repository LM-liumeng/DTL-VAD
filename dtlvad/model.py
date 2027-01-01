"""Core DTL-VAD architecture (Eqs. 1-17).

Total learned parameters beyond frozen CLIP ViT-B/16: 418,468.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .intervals import TemporalBlock, interval_coverage, span_features


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)


@dataclass(frozen=True)
class AlignedVideo:
    """Frozen CLIP features and normal-standardized video-text similarity matrix Z."""

    features: torch.Tensor
    visual: torch.Tensor
    similarity: torch.Tensor


class SharedTemporalQuery(nn.Module):
    """Description-shared temporal query with visual-similarity and distance-biased attention (Eqs. 2-3)."""

    def __init__(
        self,
        steps: int = 64,
        dilations: Sequence[int] = (1, 4, 12),
        key_dim: int = 8,
        alpha: float = 5.0,
        beta: float = 3.0,
    ):
        super().__init__()
        self.key_dim = key_dim
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.enc = nn.ModuleList(
            nn.Conv1d(2, 8, 3, padding=d, dilation=d) for d in dilations
        )
        in_ch = 8 * len(dilations)
        self.head = nn.Conv1d(in_ch, key_dim, 1)
        self.readout = nn.Sequential(
            nn.Conv1d(2 * in_ch, in_ch, 1),
            nn.GELU(),
            nn.Conv1d(in_ch, 1, 1),
        )
        t = torch.arange(steps)
        self.register_buffer("distance", (t[:, None] - t).abs().float() / steps)

    def forward(self, c: torch.Tensor, visual_sim: torch.Tensor) -> torch.Tensor:
        """Refine standardized similarity curves for all vocabulary classes.

        Args:
            c: Standardized video-text similarities ``Z^T`` of shape ``[B, K, T]``.
            visual_sim: Pairwise visual cosine similarities ``X X^T`` of shape ``[B, T, T]``.

        Returns:
            Refined class responses ``R^T`` of shape ``[B, K, T]``.
        """
        b, k, t = c.shape
        z = c.reshape(-1, t)
        inp = torch.stack((z, z - z.mean(-1, keepdim=True)), dim=1)
        h = F.gelu(torch.cat([layer(inp) for layer in self.enc], dim=1))
        key = self.head(h).transpose(1, 2)
        att = (key @ key.transpose(1, 2) / math.sqrt(self.key_dim)).view(b, k, t, t)
        att = att + visual_sim[:, None] * self.alpha - self.distance * self.beta
        context = att.flatten(0, 1).softmax(-1) @ h.transpose(1, 2)
        dz = self.readout(torch.cat([h, context.transpose(1, 2)], dim=1))
        return c + dz.view(b, k, t)


class TemporalVisualMLP(nn.Module):
    """Visual MIL head with optional parallel depthwise residual temporal convolutions."""

    def __init__(
        self,
        width: int,
        *,
        in_dim: int = 512,
        dilations: Sequence[int] = (),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.dilations = tuple(dilations)
        self.fc1 = nn.Linear(in_dim, width)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if self.dilations:
            self.dws = nn.ModuleList(
                [
                    nn.Conv1d(width, width, 3, padding=d, dilation=d, groups=width)
                    for d in self.dilations
                ]
            )
            self.ln = nn.LayerNorm(width)
        self.fc2 = nn.Linear(width, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.fc1(x)))
        if self.dilations:
            ht = h.transpose(1, 2)
            delta = sum(dw(ht) for dw in self.dws) / len(self.dws)
            h = self.ln(h + delta.transpose(1, 2))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.encode(x))


class DTLVAD(nn.Module):
    """DTL-VAD dual-branch detector with duration-debiased coverage and normal-anchored Noisy-OR fusion.

    The checkpoint stores all learned weights (418,468 parameters), the frozen CLIP text
    embeddings of the active vocabulary, normal-only similarity statistics ``(mu, sd)``,
    training visual standardization ``(center, scale)``, seen-class scoring peak calibration
    ``(offset, spread)``, and normal-only class-logit statistics ``(normal_response, noise)``.
    """

    version = "dtl-vad-v1"
    steps = 64
    views = 5

    def __init__(self, classes: Sequence[str], *, feature_dim: int = 512):
        super().__init__()
        self.classes = list(classes)
        n_all = len(self.classes)
        n_anom = n_all - 1
        if n_anom < 1:
            raise ValueError("classes must start with 'Normal' followed by at least one anomaly class")

        # Localization branch visual head (d=128, depthwise dilations 1 and 3)
        self.visual = TemporalVisualMLP(128, in_dim=feature_dim, dilations=(1, 3), dropout=0.2)
        # Scoring branch visual head (d=96, strictly framewise)
        self.mil = TemporalVisualMLP(96, in_dim=feature_dim, dilations=(), dropout=0.2)
        # Description-shared temporal query
        self.query = SharedTemporalQuery(steps=self.steps)

        # Video-level event presence context encoder (d=96, dilations 1, 3, 7 + 4-head attention)
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, 96),
            *(TemporalBlock(96, d) for d in (1, 3, 7)),
            nn.LayerNorm(96),
        )
        self.attn = nn.MultiheadAttention(96, 4, dropout=0.1, batch_first=True)
        self.context = nn.LayerNorm(96)
        self.presence = nn.Sequential(nn.Linear(192, 96), nn.GELU(), nn.Linear(96, 1))

        # Frozen vocabulary and training calibration buffers
        self.register_buffer("text", torch.zeros(n_all, feature_dim))
        self.register_buffer("mu", torch.zeros(n_all))
        self.register_buffer("sd", torch.ones(n_all))
        self.register_buffer("center", torch.zeros(2))
        self.register_buffer("scale", torch.ones(2))
        self.register_buffer("offset", torch.zeros(2))
        self.register_buffer("spread", torch.ones(2))
        self.register_buffer("normal_response", torch.zeros(n_anom))
        self.register_buffer("noise", torch.ones(n_anom))

        i, j = torch.triu_indices(self.steps, self.steps)
        self.register_buffer("i", i)
        self.register_buffer("j", j)

    @staticmethod
    def top5(x: torch.Tensor) -> torch.Tensor:
        return x.topk(5, dim=1).values.mean(1)

    @staticmethod
    def sample_indices(length: int, device: str | torch.device = "cpu") -> torch.Tensor:
        """Five-view temporal bin sampling at offsets 0.1, 0.3, 0.5, 0.7, 0.9."""
        return ((2 * torch.arange(320, device=device) + 1) * length // 640).view(64, 5).T

    def align_video_text(
        self, features: torch.Tensor, columns: torch.Tensor | None = None
    ) -> AlignedVideo:
        """Compute normal-standardized video-text similarity matrix Z (Eq. 1)."""
        if features.ndim != 3 or features.shape[1] != self.steps:
            raise ValueError(f"Expected [B, {self.steps}, D] CLIP features, got {tuple(features.shape)}")
        x = l2_normalize(features.float())
        similarity = ((x @ self.text.T - self.mu) / self.sd)[:, :, 1:]
        if columns is not None:
            similarity = similarity.index_select(-1, columns)
        return AlignedVideo(features, x, similarity)

    def multiscale_visual(self, x_unit: torch.Tensor) -> torch.Tensor:
        """Multiscale localization visual response v_t over centered windows (1, 3, 7)."""
        response = self.visual(x_unit * 10.0).transpose(1, 2)
        pooled = [
            F.avg_pool1d(response, w, 1, w // 2, count_include_pad=False) for w in (3, 7)
        ]
        return torch.cat([response, *pooled], dim=1).amax(1)

    def visual_evidence(self, x_unit: torch.Tensor) -> torch.Tensor:
        """Unstandardized outputs [v_t, g_t] of localization and scoring visual MIL heads."""
        return torch.stack(
            [self.multiscale_visual(x_unit), self.mil(x_unit * 10.0).squeeze(-1)], dim=-1
        )

    def event_context(self, video: AlignedVideo) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute scaled joint evidence H/2 and event presence logit (Eq. 12)."""
        x = video.visual
        v_hat = (self.multiscale_visual(x) - self.center[0]) / self.scale[0]
        half_h = 0.5 * (video.similarity + v_hat[:, :, None])
        h = self.encoder(x * math.sqrt(x.shape[-1]))
        y = self.context(h + self.attn(h, h, h, need_weights=False)[0])
        pooled = torch.cat([y.mean(1), y.amax(1)], dim=1)
        presence_logit = self.top5(half_h.amax(-1)) + self.presence(pooled).squeeze(-1)
        return half_h, presence_logit

    def score_anomalies(self, video: AlignedVideo) -> torch.Tensor:
        """Compute anomaly score s_t from scoring visual MIL head and shared query (Eq. 4)."""
        x = video.visual
        g_hat = (self.mil(x * 10.0).squeeze(-1) - self.center[1]) / self.scale[1]
        queries = video.similarity.transpose(1, 2).contiguous()
        response = self.query(queries, x @ x.transpose(1, 2))
        return 0.5 * (response.amax(1) + g_hat)

    def interval_logits(self, half_h: torch.Tensor) -> torch.Tensor:
        """Compute flank-contrasted interval logits L_{Jc} (Eq. 9)."""
        inner, left, right = span_features(2.0 * half_h, self.i, self.j)
        return inner + 0.5 * (left * (self.i > 0)[:, None] + right * (self.j < self.steps - 1)[:, None])

    def debiased_coverage(
        self, half_h: torch.Tensor, class_probs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute mass-matched coverage m_t and duration-debiased profile m_t^{len} (Eqs. 10-11)."""
        logits = self.interval_logits(half_h)
        log_w = (self.j - self.i + 1).to(logits.dtype).log()[None, :, None]
        m0 = (interval_coverage(logits.softmax(1), self.i, self.j, self.steps) * class_probs[:, None, :]).sum(-1)
        by_class = interval_coverage((logits - log_w).softmax(1), self.i, self.j, self.steps)
        m_len = (by_class * class_probs[:, None, :]).sum(-1)
        scale = m0.mean(1, keepdim=True) / m_len.mean(1, keepdim=True).clamp_min(1e-6)
        m = (m_len * scale).clamp_max(1.0)
        return m, m_len, m0, by_class

    def semantic_presence(self, class_logits: torch.Tensor) -> torch.Tensor:
        """Normal-anchored 3-sigma semantic event probability q_sem (Eq. 15)."""
        z_norm = (class_logits - self.normal_response) / self.noise
        return (z_norm.amax(1, keepdim=True) - 3.0).sigmoid()

    @torch.no_grad()
    def fit_normal_statistics(self, normal_features: torch.Tensor, batch_size: int = 48) -> None:
        """Recompute normal-only similarity stats (mu, sd) and calibration stats (nu^-, varsigma)."""
        x_norm = l2_normalize(normal_features.float())
        sim_all = torch.cat([b @ self.text.T for b in x_norm.split(batch_size)])
        self.mu.copy_(sim_all.mean((0, 1)))
        self.sd.copy_(sim_all.std((0, 1)).clamp_min(1e-5))
        logits = torch.cat(
            [self.top5(self.align_video_text(b).similarity) for b in normal_features.split(batch_size)]
        )
        self.normal_response.copy_(logits.mean(0))
        self.noise.copy_(logits.std(0).clamp_min(1e-5))

    @torch.no_grad()
    def calibrate_peaks(
        self, features: torch.Tensor, labels: torch.Tensor, seen_zero_based: torch.Tensor
    ) -> dict[str, list[float]]:
        """Calibrate scoring-branch peak midpoint gamma and half-gap delta on seen classes (Eq. 14)."""
        stats = []
        for batch in features.split(32):
            video = self.align_video_text(batch, seen_zero_based)
            _, presence_logit = self.event_context(video)
            s = self.score_anomalies(video)
            stats.append(torch.stack([presence_logit, s.amax(1)], dim=1))
        stat = torch.cat(stats)
        pos_mean = stat[labels > 0].mean(0)
        neg_mean = stat[labels == 0].mean(0)
        if not torch.all(pos_mean > neg_mean):
            raise ValueError("Anomalous peak statistics did not exceed normal peak statistics")
        self.offset.copy_(0.5 * (pos_mean + neg_mean))
        self.spread.copy_(0.5 * (pos_mean - neg_mean))
        return {"positive": pos_mean.tolist(), "normal": neg_mean.tolist()}

    @torch.no_grad()
    def adapt_vocabulary(
        self,
        target_classes: Sequence[str],
        target_text_embeddings: torch.Tensor,
        source_normal_features: torch.Tensor,
    ) -> "DTLVAD":
        """Transfer a trained DTL-VAD detector to a new vocabulary using source normal footage only."""
        adapted = DTLVAD(target_classes, feature_dim=self.text.shape[1]).to(self.text.device)
        vocab_keys = {"text", "mu", "sd", "normal_response", "noise"}
        shared = {k: v for k, v in self.state_dict().items() if k not in vocab_keys}
        adapted.load_state_dict(shared, strict=False)
        adapted.text.copy_(l2_normalize(target_text_embeddings.to(self.text.device).float()))
        adapted.fit_normal_statistics(source_normal_features.to(self.text.device))
        return adapted.requires_grad_(False).eval()

    def forward(
        self,
        views: torch.Tensor,
        *,
        controls: bool = False,
        extra_queries: Mapping[str, "DTLVAD"] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run 5-view inference and optional fixed-branch ablations.

        Args:
            views: Tensor of shape ``[B, 5, 64, 512]`` sampled CLIP snippet features.
            controls: If True, also returns Table IV / Table V / Fig. 4 ablation curves.
            extra_queries: Optional mapping of alternative query models for Table VI ablations.

        Returns:
            Dictionary containing ``frame`` (``[B, 64]``), ``category`` (``[B, C]``),
            ``category_time`` (``[B, 64, C]``), ``gate`` (``[B, 1]`` mean ``q_sem``),
            and optional ablation keys when ``controls=True``.
        """
        if views.ndim != 4 or views.shape[1:3] != (self.views, self.steps):
            raise ValueError(f"Expected [B, {self.views}, {self.steps}, D] input views")

        batch_size = len(views)
        video = self.align_video_text(views.flatten(0, 1).float())
        half_h, presence_logit = self.event_context(video)
        class_logits = self.top5(video.similarity)
        class_probs = class_logits.softmax(1)
        m, m_len, m0, by_class = self.debiased_coverage(half_h, class_probs)
        pi0 = presence_logit.sigmoid()[:, None]
        interval_term = pi0 * m
        local_score = (2.0 * half_h.amax(-1)).sigmoid()
        q_sem = self.semantic_presence(class_logits)

        def rank_desc(x: torch.Tensor, reverse_ties: bool = False) -> torch.Tensor:
            if reverse_ties:
                ix = (self.steps - 1) - torch.sort(x.flip(1), dim=1, descending=True, stable=True).indices
            else:
                ix = torch.sort(x, dim=1, descending=True, stable=True).indices
            return ix.argsort(dim=1)

        def calibrated_scores(model: DTLVAD) -> torch.Tensor:
            s = model.score_anomalies(video)
            return (2.0 * (s - model.offset[1]) / model.spread[1]).sigmoid()

        def noisyor(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            q_b = q_sem * b
            return a + q_b - a * q_b

        def fuse(reassigned: torch.Tensor, a: torch.Tensor = interval_term) -> torch.Tensor:
            return 0.5 * (local_score + noisyor(a, reassigned))

        def avg_views(z: torch.Tensor) -> torch.Tensor:
            return z.reshape(batch_size, self.views, *z.shape[1:]).mean(1)

        raw = calibrated_scores(self)
        order = rank_desc(m_len)
        sorted_vals = raw.sort(1, descending=True).values
        reassigned = sorted_vals.gather(1, order)

        out: dict[str, torch.Tensor] = {
            "frame": avg_views(fuse(reassigned)),
            "category": avg_views(class_probs),
            "category_time": avg_views(by_class),
            "gate": avg_views(q_sem),
        }

        if controls:
            def smooth3(z: torch.Tensor) -> torch.Tensor:
                return F.avg_pool1d(z[:, None], 3, 1, 1, count_include_pad=False)[:, 0]

            log_w = (self.j - self.i + 1).to(half_h.dtype).log()[None, :, None]
            t_idx = torch.arange(1, self.steps + 1, device=half_h.device, dtype=half_h.dtype)
            pos_count = (t_idx * (self.steps + 1 - t_idx)).expand_as(m)

            t_dir = (video.similarity * class_probs[:, None]).sum(-1)
            h_dir = (2.0 * half_h * class_probs[:, None]).sum(-1)
            logits_z = self.interval_logits(0.5 * video.similarity)
            m_z_len = (
                interval_coverage((logits_z - log_w).softmax(1), self.i, self.j, self.steps)
                * class_probs[:, None, :]
            ).sum(-1)
            inner_h, _, _ = span_features(2.0 * half_h, self.i, self.j)
            m_inner_len = (
                interval_coverage((inner_h - log_w).softmax(1), self.i, self.j, self.steps)
                * class_probs[:, None, :]
            ).sum(-1)
            m_inner_raw = (
                interval_coverage(inner_h.softmax(1), self.i, self.j, self.steps)
                * class_probs[:, None, :]
            ).sum(-1)

            interval_raw = pi0 * m0
            u_raw = sorted_vals.gather(1, rank_desc(m0))
            pi_local = self.top5(half_h.amax(-1)).sigmoid()[:, None]

            v_hat = (self.multiscale_visual(video.visual) - self.center[0]) / self.scale[0]
            z_max = video.similarity.amax(-1)

            out.update(
                original=avg_views(fuse(raw)),
                interval=avg_views(0.5 * (local_score + interval_term)),
                reassigned_only=avg_views(0.5 * (local_score + q_sem * reassigned)),
                equal=avg_views(0.5 * (local_score + 0.5 * (interval_term + reassigned))),
                no_context=avg_views(fuse(reassigned, pi_local * m)),
                no_debias=avg_views(0.5 * (local_score + noisyor(interval_raw, u_raw))),
                no_local=avg_views(noisyor(interval_term, reassigned)),
                local_only=avg_views(local_score),
                coverage=avg_views(m),
                raw_scores=avg_views(raw),
                ordered_scores=avg_views(reassigned),
                uniform=avg_views(fuse(sorted_vals.gather(1, rank_desc(pos_count)))),
                reverse_ties=avg_views(fuse(sorted_vals.gather(1, rank_desc(pos_count, True)))),
                direct_text=avg_views(fuse(sorted_vals.gather(1, rank_desc(t_dir)))),
                smooth_text=avg_views(fuse(sorted_vals.gather(1, rank_desc(smooth3(t_dir))))),
                interval_text=avg_views(fuse(sorted_vals.gather(1, rank_desc(m_z_len)))),
                direct_joint=avg_views(fuse(sorted_vals.gather(1, rank_desc(h_dir)))),
                smooth_joint=avg_views(fuse(sorted_vals.gather(1, rank_desc(smooth3(h_dir))))),
                inner=avg_views(fuse(sorted_vals.gather(1, rank_desc(m_inner_len)))),
                inner_raw=avg_views(fuse(sorted_vals.gather(1, rank_desc(m_inner_raw)))),
                visual_mil=avg_views(v_hat),
                clip_max=avg_views(z_max),
                late_fusion=avg_views(0.5 * (v_hat + z_max)),
            )
            for name, alt_model in (extra_queries or {}).items():
                alt_sorted = calibrated_scores(alt_model).sort(1, descending=True).values
                out[name] = avg_views(fuse(alt_sorted.gather(1, order)))

        return out

    def save_checkpoint(self, path: str | Path, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "version": self.version,
                "classes": self.classes,
                "feature_dim": int(self.text.shape[1]),
                "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
                "metadata": metadata or {},
            },
            path,
        )

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> "DTLVAD":
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        model = cls(payload["classes"], feature_dim=payload.get("feature_dim", 512))
        model.load_state_dict(payload["state_dict"], strict=True)
        return model.to(device).eval()
