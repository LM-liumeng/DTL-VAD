#!/usr/bin/env python3
"""Evaluate DTL-VAD checkpoints on standard, recording-disjoint, or cross-dataset protocols."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dtlvad.data import load_feature_tensors, load_manifest, recording_disjoint_folds
from dtlvad.metrics import bin_frame_counts, evaluate_predictions, paired_bootstrap_ci
from dtlvad.model import DTLVAD


@torch.inference_mode()
def predict_dataset(
    model: DTLVAD,
    views: torch.Tensor,
    *,
    batch_size: int = 8,
    controls: bool = False,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    model = model.to(device).eval()
    collected: dict[str, list[np.ndarray]] = {}
    for start in range(0, len(views), batch_size):
        batch = views[start : start + batch_size].to(device)
        out = model(batch, controls=controls)
        for key, val in out.items():
            if val.ndim == 2 and val.shape[1] == model.steps:
                collected.setdefault(key, []).append(val.cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in collected.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DTL-VAD checkpoint(s).")
    parser.add_argument("--dataset", choices=("ucf", "xd"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-root", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True, help="One checkpoint (standard) or two (fold0 fold1 for disjoint).")
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.json"))
    parser.add_argument("--split-name", choices=("standard", "A", "B"), default="standard")
    parser.add_argument("--controls", action="store_true", help="Also report Table IV/V & Fig. 4 ablations.")
    parser.add_argument("--bootstrap", action="store_true", help="Compute 500-resample 95% source-recording bootstrap CIs.")
    parser.add_argument("--transfer-text", type=Path, default=None, help="Optional target .npz text embeddings for cross-dataset transfer.")
    parser.add_argument("--source-manifest", type=Path, default=None, help="Source manifest for normal-only transfer calibration.")
    parser.add_argument("--source-feature-root", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    split_meta = json.loads(args.splits.read_text(encoding="utf-8"))
    target_classes = split_meta["classes"][args.dataset]
    seen_ids = split_meta["splits"][args.dataset][args.split_name]
    use_ap = args.dataset == "xd"

    records = load_manifest(args.manifest, args.feature_root)

    if len(args.checkpoint) == 2:
        folds = recording_disjoint_folds(records)
        test_records = []
        pred_parts: list[dict[str, np.ndarray]] = []
        for ckpt_path, (_, te_idx) in zip(args.checkpoint, folds):
            model = DTLVAD.load_checkpoint(ckpt_path, args.device)
            sub_rec = [records[i] for i in te_idx]
            views, _, _ = load_feature_tensors(sub_rec, five_views=True)
            pred_parts.append(predict_dataset(model, views, controls=args.controls, device=args.device))
            test_records.extend(sub_rec)
        preds = {k: np.concatenate([p[k] for p in pred_parts], axis=0) for k in pred_parts[0]}
    else:
        model = DTLVAD.load_checkpoint(args.checkpoint[0], args.device)
        if args.transfer_text is not None:
            if args.source_manifest is None:
                raise ValueError("--source-manifest is required for cross-dataset vocabulary transfer")
            src_records = [r for r in load_manifest(args.source_manifest, args.source_feature_root) if r.split == "train" and r.class_id == 0]
            src_normal, _, _ = load_feature_tensors(src_records, five_views=False)
            with np.load(args.transfer_text, allow_pickle=False) as tf:
                target_emb = torch.from_numpy(tf["descriptions"]).float()
            model = model.adapt_vocabulary(target_classes, target_emb, src_normal)
        test_records = [r for r in records if r.split == "test"]
        views, _, _ = load_feature_tensors(test_records, five_views=True)
        preds = predict_dataset(model, views, controls=args.controls, device=args.device)

    labels = np.asarray([r.class_id for r in test_records], dtype=np.int64)
    groups = [r.group for r in test_records]
    pos_list, neg_list = [], []
    for rec in test_records:
        raw_len = np.load(rec.feature_path, mmap_mode="r", allow_pickle=False).shape[0]
        p_c, n_c = bin_frame_counts(raw_len, rec.intervals)
        pos_list.append(p_c)
        neg_list.append(n_c)
    pos_counts = np.stack(pos_list, axis=0)
    neg_counts = np.stack(neg_list, axis=0)

    report: dict = {}
    for key, scores in preds.items():
        report[key] = evaluate_predictions(scores, labels, pos_counts, neg_counts, seen_ids, use_ap=use_ap)

    metric_label = "AP" if use_ap else "AUC"
    main_res = report["frame"]
    print(f"=== DTL-VAD Evaluation ({args.dataset.upper()}, {metric_label}) ===")
    for grp in ("seen", "unseen", "all"):
        if grp in main_res:
            r = main_res[grp]
            print(f"  {grp:7s}: Pooled {metric_label} = {r['pooled']:.2f}% | Macro AUC = {r['macro_auc']:.2f}% (n={r['n_anom']}, mixed={r['n_mixed']})")

    if args.controls and args.bootstrap and "original" in preds:
        unseen_mask = (labels > 0) & ~np.isin(labels, seen_ids)
        ci = paired_bootstrap_ci(
            preds["frame"], preds["original"], labels, pos_counts, neg_counts, groups, unseen_mask, use_ap=use_ap
        )
        report["bootstrap_coverage_minus_original"] = ci
        print(
            f"  Coverage - Original (Unseen): "
            f"{metric_label} {ci['pooled']['diff']:+.2f} [{ci['pooled']['ci_low']:.2f}, {ci['pooled']['ci_high']:.2f}] | "
            f"Macro AUC {ci['macro_auc']['diff']:+.2f} [{ci['macro_auc']['ci_low']:.2f}, {ci['macro_auc']['ci_high']:.2f}]"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.out}")


if __name__ == "__main__":
    main()
