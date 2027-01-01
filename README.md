# DTL-VAD: Open-Vocabulary Video Anomaly Detection with Decoupled Temporal Localization

Official PyTorch implementation of **DTL-VAD** (*DTL-VAD: Open-Vocabulary Video Anomaly Detection with Decoupled Temporal Localization*, Meng Liu, Qizhi Cao, Zimo Zhang, Zhaoyong Mao, and Junge Shen, Northwestern Polytechnical University).

<p align="center">
  <img src="assets/architecture.png" alt="Overview of the DTL-VAD dual-branch framework" width="100%">
</p>

## Overview

In weakly supervised open-vocabulary video anomaly detection (OV-VAD), textual descriptions often match both the anomalous event and its surrounding scene context. A detector trained solely with video-level labels can therefore predict the right video label while placing its highest frame scores outside the actual event.

**DTL-VAD** resolves this ambiguity by decoupling **anomaly scoring** from **temporal localization** on top of a frozen CLIP ViT-B/16 backbone (adding **418,468** learned parameters):

- **Scoring branch**: combines a strictly framewise visual MIL head ($d=96$) with a description-shared temporal query trained from multiscale cross-video correspondences across same-class recordings, using normal reference videos to filter shared-background matches.
- **Localization branch**: pairs a depthwise-residual multiscale visual MIL head ($d=128$, dilations 1 and 3) with standardized video–text similarity to contrast candidate event intervals against their flanks, removes combinatorial length bias via a duration-debiased posterior ($L_{Jc} - \log|J|$) with mass-matched coverage, and ranks snippets to reassign calibrated anomaly scores without altering their per-view distribution.
- **Normal-anchored Noisy-OR fusion**: combines interval and reassigned scores through a parameter-free Noisy-OR rule calibrated exclusively on normal training footage ($3\sigma$ threshold), preserving stability across unseen class rotations and cross-dataset transfer.

<p align="center">
  <img src="assets/coverage-reassignment.png" alt="Interval coverage and Noisy-OR score fusion" width="100%">
</p>

---

## Main Results

### Standard Open-Vocabulary Splits (Table II, 3-Run Mean)

| Method | Venue | UCF Seen | UCF Unseen | UCF All | XD Seen | XD Unseen | XD All |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| OVVAD | CVPR 2024 | 93.80 | 88.20 | 86.40 | 57.10 | 76.03 | 66.53 |
| PLOVAD | TCSVT 2025 | **94.90** | 87.75 | 86.78 | **64.70** | 75.55 | -- |
| Anomize | CVPR 2025 | 93.00 | 87.05 | 84.49 | 57.37 | **84.24** | 69.31 |
| NEOVAD | ICPR 2026 | 94.71 | 88.62 | **86.93** | -- | -- | -- |
| **DTL-VAD** | -- | 92.00 | **88.89** | 86.02 | 54.85 | 83.91 | **70.71** |

### Matched Single-Crop CLIP Inputs (Table III, Seed 11)

| Method | UCF Seen | UCF Unseen | UCF Macro | XD Seen | XD Unseen | XD Macro |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CLIP maximum | 58.62 | 72.81 | 59.62 | 29.03 | 74.41 | 77.33 |
| Visual MIL | 93.53 | 86.55 | 66.62 | 53.79 | 62.35 | 75.35 |
| Late fusion | 90.89 | 87.89 | 68.13 | 50.00 | 77.80 | 80.41 |
| Released PLOVAD | 93.47 | 87.47 | 66.59 | 48.27 | 78.00 | 81.83 |
| PLOVAD† | **93.91** | 86.37 | 67.37 | **57.76** | 55.63 | 76.23 |
| NEOVAD† | 92.30 | 85.88 | 64.92 | 52.30 | 55.27 | 76.02 |
| **DTL-VAD** | 92.09 | **89.01** | **71.38** | 55.70 | **84.64** | **86.73** |

### Recording-Disjoint & Cross-Dataset Transfer (Tables IV & VIII)

- **Recording-disjoint XD-Violence**: `80.55%` Unseen AP, `86.54%` Macro AUC. Score reassignment alone improves Macro AUC over the original score order by **+2.73 percentage points** (`95% CI: [1.53, 4.02]`) overall and **+1.07 percentage points** (`95% CI: [0.03, 2.20]`) after excluding long Riot clips (`+2.27 [1.01, 3.65]` over uniform coverage).
- **UCF-Crime → XD-Violence**: `73.87%` Unseen AP, **`85.18%`** Macro AUC (`+5.59` over Late fusion).
- **XD-Violence → UCF-Crime**: `77.52%` Unseen AUC, **`70.31%`** Macro AUC (`+5.51` over Late fusion, `+4.98` over full-vocabulary PLOVAD).

---

## Repository Structure

```text
DTL-VAD/
├── assets/
│   ├── architecture.png            # Figure 2 overview
│   └── coverage-reassignment.png   # Figure 3 coverage & Noisy-OR fusion
├── configs/
│   ├── default.yaml                # Complete paper hyperparameters
│   ├── splits.json                 # UCF-Crime & XD-Violence Std/A/B splits & aliases
│   └── class_descriptions.json     # Offline label-only class descriptions
├── dtlvad/
│   ├── __init__.py
│   ├── model.py                    # DTLVAD, SharedTemporalQuery, TemporalVisualMLP (418,468 params)
│   ├── intervals.py                # TemporalBlock, flank contrast (Eq. 9), coverage (Eqs. 10-11)
│   ├── matching.py                 # Cross-video supervision with normal references (Eqs. 5-6)
│   ├── training.py                 # End-to-end two-stage training from frozen CLIP features
│   ├── data.py                     # 64-bin / 5-view sampling, frame projection, disjoint 2-fold splits
│   └── metrics.py                  # Pooled AUC/AP, Macro AUC, 500-resample source bootstrap CIs
├── scripts/
│   ├── encode_descriptions.py      # Encode offline class descriptions with frozen CLIP ViT-B/16
│   ├── train.py                    # CLI training script
│   ├── evaluate.py                 # CLI evaluation, ablations, bootstrap CIs & transfer
│   └── verify_smoke.py             # Zero-data end-to-end verification test
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Installation & Quick Verification

```bash
git clone https://github.com/<your-username>/DTL-VAD.git
cd DTL-VAD
pip install -e .
# Optional (required only when encoding text descriptions with CLIP ViT-B/16):
pip install open_clip_torch
```

Run the self-contained smoke test (requires no external datasets; verifies exact `418,468` learned parameter count, multiset preservation under coverage reassignment, normal-only calibration, two-stage training, checkpoint save/load, vocabulary transfer, and bootstrap CIs):

```bash
python scripts/verify_smoke.py
```

---

## Preparing Features & Running Experiments

### 1. Visual Features and Manifest Format

Extract single-crop frozen **CLIP ViT-B/16** features every **16 frames** for each video and save each clip as a 2D float32 NumPy array of shape `[T_raw, 512]`. Prepare a JSON manifest listing all training and test clips:

```json
[
  {
    "name": "Explosion001_x264",
    "feature_path": "ucf/Explosion001_x264.npy",
    "class_id": 6,
    "split": "test",
    "group": "Explosion001_x264",
    "intervals": [[272, 415]]
  }
]
```

- `class_id`: `0` for `Normal`, `1..C` matching the class ordering in `configs/splits.json`.
- `group`: source recording identifier (on XD-Violence, clip prefix before `__#` / `__`, used to build source-recording-disjoint folds and source-level bootstrap resamples).
- `intervals`: frame-level `[start, end)` ground-truth anomaly intervals (empty list `[]` for normal videos).

### 2. Encode Offline Class Descriptions

All class descriptions used in the paper are provided in [`configs/class_descriptions.json`](configs/class_descriptions.json) (written offline from class names alone without inspecting dataset videos or annotations). Encode both descriptions and bare class names with frozen CLIP ViT-B/16:

```bash
python scripts/encode_descriptions.py --dataset ucf --out data/ucf-text-features.npz
python scripts/encode_descriptions.py --dataset xd  --out data/xd-text-features.npz
```

### 3. Train DTL-VAD

**Standard open-vocabulary splits (seeds `11`, `22`, `33`):**

```bash
for SEED in 11 22 33; do
  python scripts/train.py \
    --dataset ucf \
    --manifest data/ucf-manifest.json \
    --feature-root data/features \
    --text-features data/ucf-text-features.npz \
    --split-name standard \
    --seed $SEED \
    --out-dir checkpoints/ucf-standard
done
```

**Recording-disjoint XD-Violence (2-fold source-separated protocol):**

```bash
python scripts/train.py \
  --dataset xd \
  --manifest data/xd-manifest.json \
  --feature-root data/features \
  --text-features data/xd-text-features.npz \
  --protocol disjoint \
  --seed 11 \
  --out-dir checkpoints/xd-disjoint
```

Replace `--split-name standard` with `A` or `B` to reproduce all six class rotations in Table VII, or pass `--supervision video` / `--supervision plain` for Table VI.

### 4. Evaluate, Ablate, and Transfer

**Standard / Disjoint Evaluation with Fixed-Branch Ablations (Tables IV–V, Fig. 4) and 95% Bootstrap CIs:**

```bash
# UCF-Crime standard split
python scripts/evaluate.py \
  --dataset ucf \
  --manifest data/ucf-manifest.json \
  --feature-root data/features \
  --checkpoint checkpoints/ucf-standard/ucf-standard-seed11.pt \
  --controls --bootstrap \
  --out outputs/ucf-eval.json

# XD-Violence recording-disjoint 2-fold evaluation
python scripts/evaluate.py \
  --dataset xd \
  --manifest data/xd-manifest.json \
  --feature-root data/features \
  --checkpoint checkpoints/xd-disjoint/xd-fold0-seed11.pt checkpoints/xd-disjoint/xd-fold1-seed11.pt \
  --controls --bootstrap \
  --out outputs/xd-disjoint-eval.json
```

**Zero-Retraining Cross-Dataset Transfer (Table VIII):**

```bash
# UCF-Crime -> XD-Violence (recomputes only normal source statistics under target vocabulary)
python scripts/evaluate.py \
  --dataset xd \
  --manifest data/xd-manifest.json \
  --feature-root data/features \
  --checkpoint checkpoints/ucf-standard/ucf-standard-seed11.pt \
  --transfer-text data/xd-text-features.npz \
  --source-manifest data/ucf-manifest.json \
  --source-feature-root data/features \
  --out outputs/ucf-to-xd.json
```

---

## Complete Implementation & Reproduction Details

The full hyperparameter, protocol, and diagnostic specifications accompanying the paper are documented below and mirrored in [`configs/default.yaml`](configs/default.yaml).

### Architecture & Parameter Breakdown (418,468 Learned Parameters)

| Module | Specification | Learned Params |
| :--- | :--- | ---: |
| Localization visual head (`visual`) | `TemporalVisualMLP(d=128, dilations=(1,3), dropout=0.2)` + multiscale max over centered windows `(1, 3, 7)` | 67,073 |
| Scoring visual head (`mil`) | `TemporalVisualMLP(d=96, dilations=(), dropout=0.2)` (strictly framewise) | 49,345 |
| Shared temporal query (`query`) | Dilated Conv1d `(1, 4, 12)`, $d_k=8$, visual weight $\alpha=5$, distance penalty $\beta=3$ | 1,569 |
| Context encoder (`encoder` + `attn` + `context` + `presence`) | `Linear(512→96)` + 3 gated `TemporalBlock(96, d∈{1,3,7})` + 4-head self-attention (`dropout=0.1`) + `LayerNorm` + MLP `192→96→1` | 300,481 |
| **Total beyond frozen CLIP ViT-B/16** | | **418,468** |

### Training Schedules & Hyperparameters

| Component / Stage | Optimizer | Epochs | Batch Size | LR | Weight Decay | Extra Details |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Shared temporal query | AdamW | 16 | 48 | `2e-3` | `1e-2` | `Top-K=8`; cross-video matching: `6` same-class peers, scales `(1, 4, 16)`, $\tau=0.04$, grad clip `2.0` |
| Scoring visual MIL head | AdamW | 18 | 64 | `2e-3` | `1e-2` | `Top-K=8`; hybrid normal pool (`0.5*max + 0.5*Top-K`) + training-only seen-class aux CE (`weight=0.2`, discarded at inference), grad clip `1.0` |
| Localization visual MIL head | AdamW | 18 | 64 | `2e-3` | `1e-2` | `Top-K=5`; hybrid normal pool + training-only seen-class aux CE (`weight=0.2`, discarded at inference), grad clip `1.0` |
| Context encoder & presence head | AdamW | 4 | 24 | `2e-4` | `0.1` | Visual heads frozen in `eval()` mode; unified 4-epoch schedule selected strictly on seen-only, source-disjoint internal validation splits (validation BCE minimum at epoch 4: `0.2420` on UCF-Crime, `0.1140` on XD-Violence) |

### Seeds, Rounding, Bootstrap, and Split Bookkeeping

- **Random seeds**: Multi-run results in Tables II and VII average over fixed seeds **`11`, `22`, and `33`** (reporting sample standard deviation in Table VII). Single-run matched-input comparisons and fixed-branch ablations (Tables III–V, VIII, and Fig. 4) use seed **`11`**; Table VI fits three query models per supervision setting on fixed visual/context branches.
- **Differences & Bootstrap CIs**: All score differences in the paper are absolute percentage points computed from unrounded values before rounding to two decimal places. Paired 95% confidence intervals use the **2.5th and 97.5th percentiles** of **500** multinomial bootstrap resamples of source recordings (RNG seed `171`).
- **Temporal views**: Training samples bin centers (offset `0.5`) across `T=64` equal bins; inference averages predictions across `5` evenly spaced temporal views at bin offsets **`0.1, 0.3, 0.5, 0.7, 0.9`**, then projects each original snippet to the nearest center-view bin (ties broken in temporal order).
- **Cross-dataset transfer evaluation subset**: Target classes overlapping source training classes are excluded, treating `RoadAccidents` (UCF-Crime) and `Car accident` (XD-Violence) as the same event (`configs/splits.json`). This leaves **353** anomalous test clips on XD-Violence (UCF → XD) and **89** anomalous test videos on UCF-Crime (XD → UCF), evaluated alongside all normal target videos.

### Baseline Retraining Notes (Table III, VII, VIII)

- **PLOVAD†**: Retrained from the official repository on identical single-crop training videos using Adam (batch size up to `128`, `50` epochs, `lr=1e-3`) with classification supervision restricted to normal activity and seen anomaly classes. Because the official PLOVAD repository does not include a dedicated XD-Violence training configuration, retraining on XD-Violence follows its released UCF-Crime schedule (`lr=1e-3`), where unseen AP peaks at `60.65%` at epoch 2 before overfitting to `55.63%` at epoch 50 (compared with `54.46%` under full-vocabulary loss). Lowering the learning rate to `1e-4` reaches `65.06%` at epoch 50 (still `19.58` percentage points below DTL-VAD).
- **NEOVAD†**: Public release reports UCF-Crime scores only in Table II; in Table III we retrain NEOVAD on both benchmarks using Adam (batch size up to `128`), `30` epochs at `lr=1e-3` on UCF-Crime and `60` epochs at `lr=7e-4` on XD-Violence, with classification supervision restricted to normal activity and seen anomaly classes.

### Additional Diagnostics

- **Cross-video normal-reference filtering**: Normal-reference discounting filters **17.19%** of pair-scale match matrices on UCF-Crime and **8.18%** on XD-Violence while leaving **99.45%** (UCF-Crime) and **100%** (XD-Violence) of anomalous training videos with nonzero targets.
- **Temporal bin resolution sweep**: Increasing `T` from `64` to `128`, `256`, or native sequence length under the same learned weights changes UCF-Crime Macro AUC by at most `0.24` percentage points (95% CIs spanning zero), lowers XD-Violence unseen AP by up to `1.94` percentage points, and increases inference latency ~10×.
- **Per-video latency (5-view inference beyond frozen CLIP)**: `6.5 ms` CPU / `21.5 ms` single-sample RTX 4090 GPU on XD-Violence, and `6.7 ms` CPU / `28.2 ms` single-sample RTX 4090 GPU on UCF-Crime (batch-1 GPU timing is dominated by kernel launch overhead; batching reduces per-video GPU latency substantially). Full-video binning and all-interval marginalization target offline forensic video review rather than strict low-latency streaming.

---

## Citation

If you find this work helpful in your research, please cite:

```bibtex
@article{liu2026dtlvad,
  title   = {{DTL-VAD}: Open-Vocabulary Video Anomaly Detection with Decoupled Temporal Localization},
  author  = {Liu, Meng and Cao, Qizhi and Zhang, Zimo and Mao, Zhaoyong and Shen, Junge},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

This project is released under the [Apache License 2.0](LICENSE).
