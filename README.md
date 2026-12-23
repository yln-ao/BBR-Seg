# BBR-Seg

Official PyTorch implementation of **BBR-Seg: Boundary-Band Guided Local Refinement for 3D MRI Tumor Segmentation** (*IEEE Transactions on Instrumentation and Measurement*).

BBR-Seg formulates 3D boundary refinement as explicit spatial support estimation followed by support-gated residual-logit correction:
1. **3D Encoder-Decoder Backbone** (`bbrseg/backbone.py`): nnU-Net-style 6-stage 3D U-Net producing multi-scale decoder features and full-resolution coarse logits $Z_c$.
2. **Adaptive Boundary-band Proposal (ABP)** (`bbrseg/boundary_band.py`): fuses coarse prediction statistics, multi-scale decoder features, and 3D Sobel image gradients to predict a continuous boundary-band support map $M_{\mathrm{dyn}} \in (0, 1)$ and compute support-biased contextual attention.
3. **Band-Gated Local Refiner (BGLR)** (`bbrseg/local_refiner.py`): applies weight-shared iterative residual-logit updates gated by $M_{\mathrm{dyn}}$, trained with SDF-weighted boundary cross-entropy and support supervision (`bbrseg/losses.py`).

## 1. Installation

Python 3.10+ and PyTorch 2.4+ with CUDA are recommended.

```bash
pip install -r requirements.txt
pytest tests/test_bbrseg.py
```

## 2. Repository Structure

```text
BBR-Seg/
├── ARCHITECTURE.md           # Detailed architectural specifications, working grids & layer widths
├── bbrseg/                   # Backbone, ABP, BGLR, losses, metrics, sliding-window engine
├── configs/                  # Dataset-specific JSON configurations (EDC, UT-EndoMRI, BraTS2020)
├── data/                     # NIfTI loading, isotropic resampling, patch sampling & augmentation
├── manifests/                # Example JSON manifest template for local NIfTI paths
├── scripts/                  # Training and evaluation entry points
├── tools/                    # Parameter and FLOPs profiling tool
├── tests/                    # Unit tests
├── requirements.txt
└── LICENSE
```

## 3. Model Architecture & Complexity

Detailed architectural specifications—including the 6-stage backbone channel configuration, multi-scale feature alignment, spatial working grids ($128^3$ full-resolution cues, $32^3$ ABP/BGLR refinement grid, $16^3$ attention token grid), layer-by-layer module widths, and trilinear residual-logit reconstruction—are documented in [ARCHITECTURE.md](ARCHITECTURE.md).

Parameter counts and per-module GFLOPs (counting 3D convolutions, transposed convolutions, 3D Sobel filtering, and attention matrix multiplications at $2 \times \text{MACs}$) can be profiled directly with:

```bash
python tools/profile_flops.py --in-channels 1 --num-classes 2 --patch-size 128 128 128
```

## 4. Datasets & Preprocessing

Each MRI volume is resampled to $1\,\mathrm{mm}^3$ isotropic spacing and independently z-score normalized on a per-channel basis (no intensity statistics are pooled across validation or test subjects).

Prepare a local JSON manifest following the format in `manifests/manifest.example.json` (listing relative `images` and `label` paths under `train`, `val`, and `test` splits; multi-channel datasets such as BraTS2020 pass four ordered modality paths `[T1, T1ce, T2, FLAIR]` per case) and pass it via `--manifest`:
- **BraTS2020**: download from the official challenge portal and use `configs/brats2020_et_binary.json` or `configs/brats2020_multiclass.json`.
- **UT-EndoMRI**: download from Zenodo (`10.5281/zenodo.13749613`) and use `configs/utendomri_binary.json`.
- **Institutional EDC Cohort**: due to institutional ethics and patient privacy restrictions, raw EDC MRI scans and annotations are not publicly released. Use `configs/edc_binary.json` with a custom binary MRI manifest.

## 5. Training

Default configurations follow the manuscript protocol ($128^3$ patches, batch size 2, 1,000 epochs, SGD with Nesterov momentum 0.99, initial LR 0.01 with polynomial decay, 15-epoch coarse warm-up, $T=2$, `detach_support_gate=false`):

```bash
# BraTS2020 multi-target (WT / TC / ET)
python scripts/train.py \
    --config configs/brats2020_multiclass.json \
    --data-root /path/to/BraTS2020 \
    --manifest /path/to/brats2020_manifest.json \
    --seed 2023 \
    --output-dir outputs/brats2020_multiclass_s2023

# UT-EndoMRI ovary segmentation
python scripts/train.py \
    --config configs/utendomri_binary.json \
    --data-root /path/to/UT-EndoMRI \
    --manifest /path/to/utendomri_manifest.json \
    --seed 2023 \
    --output-dir outputs/utendomri_s2023
```

Matched support-routing controls can be run via `--support-mode` (`learned`, `full`, `uncertainty`, or `uncertainty_thresholded`):

```bash
python scripts/train.py \
    --config configs/brats2020_et_binary.json \
    --data-root /path/to/BraTS2020 \
    --manifest /path/to/brats2020_manifest.json \
    --support-mode full \
    --seed 2023 \
    --output-dir outputs/brats2020_full_support_s2023
```

## 6. Evaluation

```bash
python scripts/evaluate.py \
    --config configs/brats2020_multiclass.json \
    --checkpoint outputs/brats2020_multiclass_s2023/best.pt \
    --data-root /path/to/BraTS2020 \
    --manifest /path/to/brats2020_manifest.json \
    --split test \
    --output-dir outputs/eval_brats2020_s2023
```

`evaluate.py` restores the exact training `model_kwargs` (including `support_mode` and `uncertainty_threshold`) saved in the checkpoint, performs Gaussian-weighted sliding-window inference (`overlap=0.5`), and writes per-case metrics (`case_metrics.csv`) and summary statistics (`summary.json`). For single-sided empty masks (empty prediction with non-empty reference, or vice versa), `DSC` and `NSD` are recorded as `0.0` (and `1.0` when both are empty), while undefined surface distances (`HD95`, `ASD`) are recorded as `NaN` and summarized alongside explicit case counts (`n_total`, `n_valid_hd95`, `n_valid_asd`, `n_valid_nsd`, `n_empty_prediction`, `n_empty_reference`, `n_both_empty`).

## 7. Citation & License

If you find this code useful in your research, please cite:

```bibtex
@article{ma2026bbrseg,
  title   = {BBR-Seg: Boundary-Band Guided Local Refinement for 3D MRI Tumor Segmentation},
  author  = {Ma, ZhenKai and Le, Weijie and Zhang, He and Chu, Xiao and Zhu, Zhengfei and Zhou, Qing and Zhou, Mei and Li, Qingli and Qiu, Song},
  journal = {IEEE Transactions on Instrumentation and Measurement},
  year    = {2026}
}
```

This repository is released under the [MIT License](LICENSE).
