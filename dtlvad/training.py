"""Two-stage end-to-end training of DTL-VAD from frozen CLIP features."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .matching import build_cross_video_targets
from .model import DTLVAD, SharedTemporalQuery, TemporalVisualMLP, l2_normalize


CONTEXT_MODULES = ("encoder", "attn", "context", "presence")


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _window_max(z: torch.Tensor, widths: Sequence[int] = (1, 3, 7)) -> torch.Tensor:
    zt = z.transpose(1, 2)
    pooled = [
        zt if w == 1 else F.avg_pool1d(zt, w, 1, w // 2, count_include_pad=False)
        for w in widths
    ]
    return torch.cat(pooled, dim=1).amax(dim=1)


def _hybrid_normal_pool(score: torch.Tensor, labels: torch.Tensor, k: int) -> torch.Tensor:
    """Top-K pooling on anomalous videos; 0.5*(max + Top-K) pooling on normal videos."""
    topk_mean = score.topk(k, dim=1).values.mean(1)
    neg_pool = 0.5 * score.amax(1) + 0.5 * topk_mean
    return torch.where(labels > 0, topk_mean, neg_pool)


@dataclass
class TrainConfig:
    seed: int = 11
    query_epochs: int = 16
    query_batch_size: int = 48
    query_lr: float = 2e-3
    query_wd: float = 1e-2
    query_top_k: int = 8
    query_supervision: str = "matched"  # "video", "plain", or "matched"
    match_peers: int = 6
    match_scales: tuple[int, ...] = (1, 4, 16)
    match_tau: float = 0.04
    visual_epochs: int = 18
    visual_batch_size: int = 64
    visual_lr: float = 2e-3
    visual_wd: float = 1e-2
    visual_aux_weight: float = 0.2
    context_epochs: int = 4
    context_batch_size: int = 24
    context_lr: float = 2e-4
    context_wd: float = 0.1


def fit_visual_head(
    features: torch.Tensor,
    labels: torch.Tensor,
    seen_class_ids: Sequence[int],
    *,
    width: int,
    dilations: Sequence[int],
    use_multiscale_window: bool,
    k_pool: int,
    aux_weight: float = 0.2,
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 11,
) -> TemporalVisualMLP:
    """Train either the localization (d=128, dw=(1,3)) or scoring (d=96, dw=()) visual MIL head."""
    seed_everything(seed)
    device = features.device
    class_to_idx = {int(c): idx for idx, c in enumerate(seen_class_ids)}
    y_cls = torch.tensor(
        [class_to_idx.get(int(c), -1) for c in labels.tolist()], device=device, dtype=torch.long
    )

    head = TemporalVisualMLP(
        width, in_dim=features.shape[-1], dilations=dilations, dropout=0.2
    ).to(device)
    aux_cls = nn.Linear(width, len(seen_class_ids)).to(device)
    params = list(head.parameters()) + list(aux_cls.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    x_scaled = l2_normalize(features.float()) * 10.0

    for ep in range(epochs):
        head.train()
        aux_cls.train()
        order = np.random.default_rng(seed + 1009 * ep).permutation(len(features))
        n_chunks = (len(order) + batch_size - 1) // batch_size
        for chunk in np.array_split(order, n_chunks):
            bx = x_scaled[chunk]
            by = labels[chunk]
            h = head.encode(bx)
            z = head.fc2(h)
            score = _window_max(z) if use_multiscale_window else z.squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(
                _hybrid_normal_pool(score, by, k_pool), (by > 0).float()
            )
            pos = by > 0
            if aux_weight > 0.0 and pos.any():
                bag_cls = aux_cls(h[pos]).topk(k_pool, dim=1).values.mean(1)
                loss = loss + aux_weight * F.cross_entropy(bag_cls, y_cls[chunk][pos])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

    return head.eval()


def fit_shared_query(
    features: torch.Tensor,
    similarity_seen: torch.Tensor,
    labels: torch.Tensor,
    seen_class_ids: Sequence[int],
    targets: torch.Tensor | None,
    *,
    k_pool: int = 8,
    epochs: int = 16,
    batch_size: int = 48,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 11,
) -> SharedTemporalQuery:
    """Train the description-shared temporal query under Eqs. (7)-(8)."""
    seed_everything(seed)
    device = features.device
    class_to_idx = {int(c): idx for idx, c in enumerate(seen_class_ids)}
    y_seen = torch.tensor(
        [class_to_idx.get(int(c), -1) for c in labels.tolist()], device=device, dtype=torch.long
    )

    query = SharedTemporalQuery(steps=features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(query.parameters(), lr=lr, weight_decay=weight_decay)

    x_unit = l2_normalize(features.float())
    rel_all = x_unit @ x_unit.transpose(1, 2)
    z_all = similarity_seen.transpose(1, 2).contiguous()  # [N, |S|, T]
    n_seen = len(seen_class_ids)
    gen = torch.Generator().manual_seed(seed)

    for _ in range(epochs):
        query.train()
        for cpu_idx in torch.randperm(len(features), generator=gen).split(batch_size):
            idx = cpu_idx.to(device)
            ids = y_seen[idx]
            present = ids >= 0
            one_hot = (
                torch.arange(n_seen, device=device)[None, :] == ids[:, None]
            ).float()

            logits = query(z_all[idx], rel_all[idx])  # [B, |S|, T]
            bag_logits = logits.topk(k_pool, dim=-1).values.mean(-1)  # [B, |S|]

            # Eq. (8): video-level presence + seen-class cross-entropy
            raw = torch.where(present, (bag_logits * one_hot).sum(1), bag_logits.amax(1))
            loss = F.binary_cross_entropy_with_logits(raw, present.float())
            loss = loss + (
                F.cross_entropy(bag_logits, ids.clamp_min(0), reduction="none") * present
            ).mean()

            # Eq. (7): temporal alignment with cross-video targets q
            if targets is not None:
                q_batch = targets[idx]
                active = q_batch.sum(1) > 0
                if active.any():
                    loc = (logits * one_hot[:, :, None]).sum(1)
                    loss = loss - (q_batch * loc.log_softmax(1)).sum(1).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(query.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()

    return query.eval()


def fit_context_presence(
    model: DTLVAD,
    features: torch.Tensor,
    labels: torch.Tensor,
    seen_class_ids: Sequence[int],
    *,
    epochs: int = 4,
    batch_size: int = 24,
    lr: float = 2e-4,
    weight_decay: float = 0.1,
    seed: int = 11,
) -> list[float]:
    """Stage 2: freeze visual heads and train the context encoder & presence head (Eq. 13)."""
    seed_everything(seed)
    device = features.device
    cols = torch.tensor(list(seen_class_ids), device=device, dtype=torch.long)

    params = []
    for name, param in model.named_parameters():
        trainable = name.split(".")[0] in CONTEXT_MODULES
        param.requires_grad_(trainable)
        if trainable:
            params.append(param)

    # Precompute frozen localization prior strictly in eval() mode (no dropout noise)
    model.eval()
    x_unit = l2_normalize(features.float())
    with torch.no_grad():
        v_raw = torch.cat([model.multiscale_visual(b) for b in x_unit.split(64)])
        v_hat = (v_raw - model.center[0]) / model.scale[0]
        z_seen = (x_unit @ model.text[cols].T - model.mu[cols]) / model.sd[cols]
        prior = model.top5(0.5 * (v_hat + z_seen.amax(-1)))
        target = labels.gt(0).float()

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    epoch_losses: list[float] = []
    scale_x = math.sqrt(features.shape[-1])

    for key in CONTEXT_MODULES:
        getattr(model, key).train()

    for ep in range(epochs):
        losses = []
        order = np.random.default_rng(seed + 1009 * ep).permutation(len(x_unit))
        n_chunks = (len(order) + batch_size - 1) // batch_size
        for chunk in np.array_split(order, n_chunks):
            h = model.encoder(x_unit[chunk] * scale_x)
            y = model.context(h + model.attn(h, h, h, need_weights=False)[0])
            pred = prior[chunk] + model.presence(torch.cat((y.mean(1), y.amax(1)), dim=1)).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(pred, target[chunk])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        epoch_losses.append(float(torch.stack(losses).mean()))

    model.eval()
    return epoch_losses


def train_dtlvad(
    features: torch.Tensor,
    labels: np.ndarray,
    groups: Sequence[str],
    classes: Sequence[str],
    text_embeddings: torch.Tensor,
    seen_class_ids: Sequence[int],
    config: TrainConfig | None = None,
    device: str | torch.device | None = None,
) -> tuple[DTLVAD, dict]:
    """Train a complete DTL-VAD detector from scratch on frozen CLIP features."""
    cfg = config or TrainConfig()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    seed_everything(cfg.seed)
    feat = features.to(device).float()
    y_np = np.asarray(labels, dtype=np.int64)
    y_t = torch.as_tensor(y_np, device=device, dtype=torch.long)

    model = DTLVAD(classes, feature_dim=feat.shape[-1]).to(device)
    with torch.no_grad():
        model.text.copy_(l2_normalize(text_embeddings.to(device).float()))
        model.fit_normal_statistics(feat[y_t == 0])

    # Stage 1a: Cross-video supervision and shared temporal query
    seen_zero = torch.tensor([int(c) - 1 for c in seen_class_ids], device=device, dtype=torch.long)
    match_stats: dict[str, float] = {}
    targets = None
    if cfg.query_supervision != "video":
        targets, match_stats = build_cross_video_targets(
            feat,
            y_np,
            groups,
            num_peers=cfg.match_peers,
            scales=cfg.match_scales,
            tau=cfg.match_tau,
            use_normal_reference=(cfg.query_supervision == "matched"),
            seed=cfg.seed,
        )

    sim_seen = model.align_video_text(feat, seen_zero).similarity
    query_net = fit_shared_query(
        feat,
        sim_seen,
        y_t,
        seen_class_ids,
        targets,
        k_pool=cfg.query_top_k,
        epochs=cfg.query_epochs,
        batch_size=cfg.query_batch_size,
        lr=cfg.query_lr,
        weight_decay=cfg.query_wd,
        seed=cfg.seed,
    )
    model.query.load_state_dict(query_net.state_dict())

    # Stage 1b: Localization visual head (d=128, dw=(1,3)) & Scoring visual head (d=96, framewise)
    vis_head = fit_visual_head(
        feat,
        y_t,
        seen_class_ids,
        width=128,
        dilations=(1, 3),
        use_multiscale_window=True,
        k_pool=5,
        aux_weight=cfg.visual_aux_weight,
        epochs=cfg.visual_epochs,
        batch_size=cfg.visual_batch_size,
        lr=cfg.visual_lr,
        weight_decay=cfg.visual_wd,
        seed=cfg.seed,
    )
    mil_head = fit_visual_head(
        feat,
        y_t,
        seen_class_ids,
        width=96,
        dilations=(),
        use_multiscale_window=False,
        k_pool=8,
        aux_weight=cfg.visual_aux_weight,
        epochs=cfg.visual_epochs,
        batch_size=cfg.visual_batch_size,
        lr=cfg.visual_lr,
        weight_decay=cfg.visual_wd,
        seed=cfg.seed,
    )
    model.visual.load_state_dict(vis_head.state_dict())
    model.mil.load_state_dict(mil_head.state_dict())

    # Standardize both visual heads over training snippets
    model.eval()
    with torch.no_grad():
        x_unit = l2_normalize(feat)
        v_ev = torch.cat([model.visual_evidence(b) for b in x_unit.split(64)])
        model.center.copy_(v_ev.mean((0, 1)))
        model.scale.copy_(v_ev.std((0, 1)).clamp_min(1e-5))

    # Stage 2: Freeze visual heads and train context encoder + presence head
    ctx_losses = fit_context_presence(
        model,
        feat,
        y_t,
        seen_class_ids,
        epochs=cfg.context_epochs,
        batch_size=cfg.context_batch_size,
        lr=cfg.context_lr,
        weight_decay=cfg.context_wd,
        seed=cfg.seed,
    )

    # Calibrate scoring-branch peak statistics on seen training classes (Eq. 14)
    model.eval()
    peak_stats = model.calibrate_peaks(feat, y_t, seen_zero)
    model.fit_normal_statistics(feat[y_t == 0])
    model.requires_grad_(False).eval()

    logs = {
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "match_stats": match_stats,
        "context_train_bce": ctx_losses,
        "peak_calibration": peak_stats,
    }
    return model, logs
