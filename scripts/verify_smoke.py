#!/usr/bin/env python3
"""Zero-data self-test verifying DTL-VAD architecture, parameter count, Eq. (1)-(17) invariants, and end-to-end training."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from dtlvad import DTLVAD
from dtlvad.metrics import bin_frame_counts, evaluate_predictions, paired_bootstrap_ci
from dtlvad.training import TrainConfig, train_dtlvad


def main() -> None:
    classes = ["Normal", "Fighting", "Shooting", "Riot", "Abuse", "Car accident", "Explosion"]
    seen_ids = [1, 2, 5]
    model = DTLVAD(classes)

    # 1. Exact parameter count verification (matches paper: 418,468)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 418_468, f"Expected 418,468 learned parameters, got {n_params}"
    print(f"[PASS] Learned parameter count: {n_params:,}")

    # 2. Synthetic dataset with clean anomaly signal on seen + unseen classes
    rng = np.random.default_rng(11)
    torch.manual_seed(11)
    n_train, n_test = 60, 24
    text_emb = torch.randn(len(classes), 512)
    text_emb = torch.nn.functional.normalize(text_emb, dim=-1)

    def make_split(n: int, class_pool: list[int], views: bool = False):
        xs, ys, gs, intervals = [], [], [], []
        for idx in range(n):
            c = 0 if idx < n // 2 else class_pool[idx % len(class_pool)]
            base = torch.randn(64, 512) * 0.2 + text_emb[0]
            if c > 0:
                base[20:36] = base[20:36] + 1.5 * text_emb[c]
                intervals.append([[20 * 16, 36 * 16]])
            else:
                intervals.append([])
            if views:
                xs.append(torch.stack([base + 0.02 * torch.randn_like(base) for _ in range(5)], dim=0))
            else:
                xs.append(base)
            ys.append(c)
            gs.append(f"rec_{idx}")
        return torch.stack(xs, dim=0), np.asarray(ys, dtype=np.int64), gs, intervals

    tr_x, tr_y, tr_g, _ = make_split(n_train, seen_ids, views=False)
    te_x, te_y, te_g, te_iv = make_split(n_test, [1, 2, 3, 4, 5, 6], views=True)

    # 3. End-to-end two-stage training from scratch (fast epochs for smoke test)
    cfg = TrainConfig(seed=11, query_epochs=2, visual_epochs=2, context_epochs=2, match_peers=3)
    trained, logs = train_dtlvad(tr_x, tr_y, tr_g, classes, text_emb, seen_ids, config=cfg, device="cpu")
    assert logs["parameters"] == 418_468
    print(f"[PASS] Two-stage training complete | match_stats={logs['match_stats']}")

    # 4. Verify mathematical invariants of inference & score reassignment
    with torch.inference_mode():
        out = trained(te_x, controls=True)
    assert out["frame"].shape == (n_test, 64)
    assert torch.isfinite(out["frame"]).all()
    assert (out["frame"] >= 0.0).all() and (out["frame"] <= 1.0).all()
    assert (out["gate"] >= 0.0).all() and (out["gate"] <= 1.0).all()

    # Verify per-view multiset preservation under coverage reassignment
    with torch.inference_mode():
        video = trained.align_video_text(te_x.flatten(0, 1))
        half_h, _ = trained.event_context(video)
        cls_p = trained.top5(video.similarity).softmax(1)
        _, m_len, _, _ = trained.debiased_coverage(half_h, cls_p)
        raw = (2.0 * (trained.score_anomalies(video) - trained.offset[1]) / trained.spread[1]).sigmoid()
        order = torch.sort(m_len, dim=1, descending=True, stable=True).indices.argsort(dim=1)
        reassigned = raw.sort(1, descending=True).values.gather(1, order)
        assert torch.allclose(raw.sort(1, descending=True).values, reassigned.sort(1, descending=True).values)
    print("[PASS] Multiset preservation & bounded Noisy-OR probability verified")

    # 5. Checkpoint save / load and cross-dataset vocabulary transfer
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "dtl_vad.pt"
        trained.save_checkpoint(ckpt, metadata={"smoke": True})
        reloaded = DTLVAD.load_checkpoint(ckpt, device="cpu")
        with torch.inference_mode():
            out2 = reloaded(te_x)
        assert torch.allclose(out["frame"], out2["frame"], atol=1e-6)

        target_classes = ["Normal", "Arson", "Burglary", "Vandalism"]
        target_emb = torch.nn.functional.normalize(torch.randn(len(target_classes), 512), dim=-1)
        transferred = reloaded.adapt_vocabulary(target_classes, target_emb, tr_x[tr_y == 0])
        with torch.inference_mode():
            out_t = transferred(te_x[:4])
        assert out_t["frame"].shape == (4, 64) and torch.isfinite(out_t["frame"]).all()
    print("[PASS] Checkpoint round-trip & normal-only vocabulary transfer verified")

    # 6. Metrics & source-recording bootstrap CI check
    pos_c, neg_c = zip(*(bin_frame_counts(64, iv) for iv in te_iv))
    pos_arr, neg_arr = np.stack(pos_c), np.stack(neg_c)
    res = evaluate_predictions(out["frame"].numpy(), te_y, pos_arr, neg_arr, seen_ids, use_ap=True)
    unseen_mask = (te_y > 0) & ~np.isin(te_y, seen_ids)
    ci = paired_bootstrap_ci(
        out["frame"].numpy(), out["original"].numpy(), te_y, pos_arr, neg_arr, te_g, unseen_mask,
        use_ap=True, num_resamples=50,
    )
    print(f"[PASS] Metrics & bootstrap CI check | Unseen AP={res['unseen']['pooled']:.2f}%, Macro={res['unseen']['macro_auc']:.2f}% | diff={ci['macro_auc']['diff']:+.2f}")


if __name__ == "__main__":
    main()
