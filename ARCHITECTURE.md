# Architectural Specifications

This document specifies the exact tensor shapes, spatial working grids, channel configurations, and layer definitions of the released BBR-Seg implementation (`bbrseg/`).

## 1. Backbone Configuration (`bbrseg/backbone.py`)

BBR-Seg uses a 6-stage nnU-Net-style 3D encoder-decoder (`UNet3D`) with two `3x3x3 Conv3d + InstanceNorm3d (affine=True) + LeakyReLU(0.01)` layers per stage, strided `3x3x3` downsampling (`stride=2`), and `2x2x2` transposed-convolution upsampling.

| Stage | Spatial Resolution (for $128^3$ input) | Channels | Decoder Feature Exported |
| :--- | :---: | :---: | :---: |
| Stage 1 | $128 \times 128 \times 128$ | 16 | $F_1$ |
| Stage 2 | $64 \times 64 \times 64$ | 24 | $F_{1/2}$ |
| Stage 3 | $32 \times 32 \times 32$ | 56 | $F_{1/4}$ |
| Stage 4 | $16 \times 16 \times 16$ | 216 | — |
| Stage 5 | $8 \times 8 \times 8$ | 360 | — |
| Stage 6 | $4 \times 4 \times 4$ | 376 | Bottleneck |

A `1x1x1` convolution (`coarse_head`) maps $F_1$ to full-resolution coarse logits $Z_c \in \mathbb{R}^{B \times K \times D \times H \times W}$.

## 2. Spatial Working Grids

Coarse probabilities $P_c$, prediction statistics $S_p$, and 3D Sobel image gradients $G_X$ are computed at the full input resolution. For computational efficiency, ABP feature encoding and BGLR iterative residual refinement operate on a stride-4 working grid ($32^3$ for a $128^3$ input patch), and support-biased contextual attention operates on a stride-8 token grid ($16^3$).

| Component | Spatial Resolution (for $128^3$ input) |
| :--- | :---: |
| Input volume $X$ | $128 \times 128 \times 128$ |
| Coarse logits $Z_c$ and probabilities $P_c$ | $128 \times 128 \times 128$ |
| Prediction statistics $S_p = [P_c, U, \widetilde{U}, P_m]$ | $128 \times 128 \times 128$ |
| 3D Sobel gradient magnitude $G_X$ | $128 \times 128 \times 128$ |
| Multi-scale decoder fusion $F_{\mathrm{multi}}^{L}$ | $32 \times 32 \times 32$ |
| ABP multi-branch encoding and fusion | $32 \times 32 \times 32$ |
| Dynamic support prediction $M_{\mathrm{low}}$ | $32 \times 32 \times 32$ |
| Support-biased attention token grid | $16 \times 16 \times 16$ |
| BGLR iterative residual updates ($T=2$, shared weights) | $32 \times 32 \times 32$ |
| Final refined logits $Z_r$ and upsampled support $M_{\mathrm{dyn}}$ | $128 \times 128 \times 128$ |

## 3. Multi-Scale Feature Alignment

The decoder features at full, half, and quarter resolutions ($F_1, F_{1/2}, F_{1/4}$ with `16 + 24 + 56 = 96` channels total) are aligned to the common stride-4 working grid before concatenation. Full-resolution and half-resolution features are downsampled via trilinear interpolation (`align_corners=False`), while $F_{1/4}$ is kept at its native resolution:

$$
F_{\mathrm{multi}}^{L} = \operatorname{Concat}\!\left(F_{1/4},\; \operatorname{Down}_2(F_{1/2}),\; \operatorname{Down}_4(F_1)\right) \in \mathbb{R}^{B \times 96 \times (D/4) \times (H/4) \times (W/4)}
$$

Similarly, $S_p$ ($K+3$ channels) and $G_X$ ($1$ channel) are computed at full resolution and trilinearly resampled to $(D/4, H/4, W/4)$ before entering their respective ABP encoding branches.

## 4. Adaptive Boundary-Band Proposal (`bbrseg/boundary_band.py`)

| Submodule | Layer Sequence | In $\rightarrow$ Out Channels | Norm / Activation |
| :--- | :--- | :---: | :--- |
| Decoder branch `E_F` | `Conv3d(3)` $\rightarrow$ `Conv3d(3)` | $96 \rightarrow 32 \rightarrow 32$ | `InstanceNorm3d + LeakyReLU(0.01)` |
| Statistics branch `E_P` | `Conv3d(1)` $\rightarrow$ `Conv3d(3)` | $(K+3) \rightarrow 32 \rightarrow 32$ | `LeakyReLU(0.01)`, then `IN + LeakyReLU` |
| Gradient branch `E_G` | `Conv3d(3)` $\rightarrow$ `Conv3d(3)` | $1 \rightarrow 16 \rightarrow 32$ | `LeakyReLU(0.01)`, then `IN + LeakyReLU` |
| Fusion `phi_fuse` | `Conv3d(1)` | $96 \rightarrow 32$ | `InstanceNorm3d + LeakyReLU(0.01)` |
| Multi-branch dilated | Parallel `Conv3d(3, dilation=1, 2, 4)` | $32 \rightarrow 8$ each (concat $56$) | `InstanceNorm3d + LeakyReLU(0.01)` |
| Support head `phi_pred` | `Conv3d(3)` $\rightarrow$ `Conv3d(3)` $\rightarrow$ `Conv3d(1)` | $56 \rightarrow 32 \rightarrow 16 \rightarrow 1$ | `IN + LeakyReLU`, final `sigmoid` (bias init `-2.0`) |
| Attention projections | `psi_q`, `psi_k`, `psi_v` (`Conv3d(1)`, no bias) | $K/96/96 \rightarrow 32$ | Stride-8 token grid ($16^3$) |

Support-biased attention applies key-side log-support bias $\log(m_s + \epsilon)$ with $\epsilon = 10^{-6}$ before key-wise softmax and gates the reshaped output by $M_s$. By default, `detach_support_gate=False`.

Supported routing modes (`--support-mode`):
- `learned`: continuous learned support $M_{\mathrm{dyn}}$ predicted by ABP.
- `full`: matched all-voxel control ($M_{\mathrm{active}} \equiv 1$).
- `uncertainty`: continuous smoothed uncertainty cue $\widetilde{U} \in [0, 1]$.
- `uncertainty_thresholded`: thresholded binary uncertainty mask $\mathbb{I}(\widetilde{U} > \tau_u)$ (configurable via `--uncertainty-threshold`, default `0.30`).
- `zero`: zero routing control ($M_{\mathrm{active}} \equiv 0$).

## 5. Band-Gated Local Refinement & Residual Reconstruction (`bbrseg/local_refiner.py`, `bbrseg/bbrseg_model.py`)

BGLR initializes the low-resolution logit state from $Z_c$ and performs $T$ weight-shared iterative updates on the stride-4 working grid. The accumulated residual logits are trilinearly upsampled and added back to $Z_c$:

$$
Z_{\mathrm{low}}^{(0)} = \operatorname{Down}_4(Z_c), \qquad Z_{\mathrm{low}}^{(t+1)} = Z_{\mathrm{low}}^{(t)} + \eta_t M_{\mathrm{low}} \odot \Delta^{(t)}, \qquad Z_r = Z_c + \operatorname{Up}_4\!\left(Z_{\mathrm{low}}^{(T)} - Z_{\mathrm{low}}^{(0)}\right)
$$

| Submodule | Specification | Channels ($C_h = 32$) |
| :--- | :--- | :---: |
| Input embeddings `psi_z`, `psi_att`, `psi_m` | `Conv3d(1)` each, concatenated into $H_0^{(t)}$ | $8 + 16 + 8 = 32$ |
| Masked Residual Blocks (`L = 3`) | `H + M_low * (Conv3d(3)-IN-LR -> Conv3d(1)-IN-LR)(H)` | $32 \rightarrow 32$ |
| Logit projection `xi` | `Conv3d(1)` (zero-initialized), bounded by $\delta_{\max}\tanh(\cdot)$ ($\delta_{\max}=1.0$) | $32 \rightarrow K$ |
| Per-step gate $\eta_t = \sigma(\alpha_t)$ | Independent learnable scalar per step (initialized to `0.9`) | $T = 2$ default |

## 6. Losses & Complexity Profiling (`bbrseg/losses.py`, `tools/profile_flops.py`)

- **SDF-weighted boundary cross-entropy**: computed per valid class with a definable boundary inside the current patch, averaged over valid classes within each patch and subsequently over valid patches in a mini-batch (returns zero if no patch in a mini-batch has a valid boundary class).
- **Support supervision**: $M_{\mathrm{low}}$ is trilinearly upsampled to full input resolution to compute $\mathcal{L}_{\mathrm{band}}$ (BCE against morphological boundary band of radius $r_b=2$; class-union `max` for multi-class tasks) and $\mathcal{L}_{\mathrm{sp}}$ (mean support).
- **Complexity profiling**: parameter counts and per-module GFLOPs (counting 3D convolutions, transposed convolutions, 3D Sobel filtering, and attention matrix multiplications at $2 \times \text{MACs}$) can be inspected directly via:

```bash
python tools/profile_flops.py --in-channels 1 --num-classes 2 --patch-size 128 128 128
```
