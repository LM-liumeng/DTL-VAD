#!/usr/bin/env python3
"""Encode offline class descriptions (and bare class names) using frozen CLIP ViT-B/16."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def _load_clip(device: str):
    try:
        import open_clip

        model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai", device=device)
        tokenizer = open_clip.get_tokenizer("ViT-B-16")
        model.eval()
        return model, tokenizer, "open_clip"
    except ImportError:
        import clip  # type: ignore

        model, _ = clip.load("ViT-B/16", device=device)
        model.eval()
        return model, clip.tokenize, "openai_clip"


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode DTL-VAD class descriptions with CLIP ViT-B/16.")
    parser.add_argument("--dataset", choices=("ucf", "xd"), required=True)
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.json"))
    parser.add_argument("--descriptions", type=Path, default=Path("configs/class_descriptions.json"))
    parser.add_argument("--out", type=Path, required=True, help="Output .npz file path.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    classes = json.loads(args.splits.read_text(encoding="utf-8"))["classes"][args.dataset]
    desc_map = json.loads(args.descriptions.read_text(encoding="utf-8"))["descriptions"]
    descriptions = [desc_map[c] for c in classes]
    plain = [
        "normal" if c == "Normal" else ("road accident" if c == "RoadAccidents" else c.lower())
        for c in classes
    ]

    model, tokenizer, backend = _load_clip(args.device)
    texts = plain + descriptions
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            if backend == "open_clip":
                tokens = tokenizer(texts[start : start + 32]).to(args.device)
            else:
                tokens = tokenizer(texts[start : start + 32], truncate=True).to(args.device)
            emb = model.encode_text(tokens).float()
            chunks.append(emb.cpu().numpy())

    encoded = np.concatenate(chunks, axis=0)
    n = len(classes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        classes=np.asarray(classes),
        plain=encoded[:n],
        descriptions=encoded[n : 2 * n],
    )
    print(f"Saved {args.dataset} text embeddings ({encoded[:n].shape}) via {backend} -> {args.out}")


if __name__ == "__main__":
    main()
