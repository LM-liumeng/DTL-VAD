#!/usr/bin/env python3
"""Train DTL-VAD end-to-end from frozen CLIP features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dtlvad.data import load_feature_tensors, load_manifest, recording_disjoint_folds
from dtlvad.training import TrainConfig, train_dtlvad


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DTL-VAD on UCF-Crime or XD-Violence.")
    parser.add_argument("--dataset", choices=("ucf", "xd"), required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON video manifest.")
    parser.add_argument("--feature-root", type=Path, default=None, help="Root folder for relative feature paths.")
    parser.add_argument("--text-features", type=Path, required=True, help="Encoded .npz text embeddings.")
    parser.add_argument("--text-key", choices=("descriptions", "plain"), default="descriptions")
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.json"))
    parser.add_argument("--split-name", choices=("standard", "A", "B"), default="standard")
    parser.add_argument("--protocol", choices=("standard", "disjoint"), default="standard")
    parser.add_argument("--supervision", choices=("video", "plain", "matched"), default="matched")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    split_meta = json.loads(args.splits.read_text(encoding="utf-8"))
    classes = split_meta["classes"][args.dataset]
    seen_ids = split_meta["splits"][args.dataset][args.split_name]

    with np.load(args.text_features, allow_pickle=False) as tf:
        text_emb = torch.from_numpy(tf[args.text_key]).float()

    records = load_manifest(args.manifest, args.feature_root)
    cfg = TrainConfig(seed=args.seed, query_supervision=args.supervision)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.protocol == "disjoint":
        fold_specs = [
            (f"fold{fid}", tr_idx)
            for fid, (tr_idx, _) in enumerate(recording_disjoint_folds(records))
        ]
    else:
        tr_idx = [
            i
            for i, r in enumerate(records)
            if r.split == "train" and (r.class_id == 0 or r.class_id in seen_ids)
        ]
        fold_specs = [(args.split_name, tr_idx)]

    summary = {}
    for tag, train_indices in fold_specs:
        filtered = [
            records[i]
            for i in train_indices
            if records[i].class_id == 0 or records[i].class_id in seen_ids
        ]
        feat, labels, groups = load_feature_tensors(filtered, five_views=False)
        model, logs = train_dtlvad(
            feat,
            labels,
            groups,
            classes,
            text_emb,
            seen_ids,
            config=cfg,
            device=args.device,
        )
        ckpt_path = args.out_dir / f"{args.dataset}-{tag}-seed{args.seed}.pt"
        model.save_checkpoint(
            ckpt_path,
            metadata={
                "dataset": args.dataset,
                "split": args.split_name,
                "protocol": args.protocol,
                "seen_class_ids": seen_ids,
                "seed": args.seed,
                "supervision": args.supervision,
            },
        )
        summary[tag] = {"checkpoint": str(ckpt_path), **logs}
        print(
            f"[{args.dataset}/{tag}] seed={args.seed} params={logs['parameters']} "
            f"ctx_bce={logs['context_train_bce'][-1]:.4f} -> {ckpt_path}"
        )

    (args.out_dir / f"train-summary-seed{args.seed}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
