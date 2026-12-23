from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import UNet3D
from .boundary_band import AdaptiveBoundaryBandProposal
from .local_refiner import BandGatedLocalRefiner


def _resize3d(x: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    target = (int(size[0]), int(size[1]), int(size[2]))
    if x.shape[2:] == target:
        return x
    return F.interpolate(x, size=target, mode="trilinear", align_corners=False)


class BBRSegModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        channels: Sequence[int] = (16, 24, 56, 216, 360, 376),
        abp_stride: int = 4,
        refiner_stride: int = 4,
        abp_branch_channels: int = 32,
        abp_fusion_channels: int = 32,
        abp_dilated_channels: int = 8,
        abp_attention_channels: int = 32,
        attention_stride: int = 8,
        boundary_gamma: float = 100.0,
        attention_eps: float = 1e-6,
        uncertainty_threshold: float = 0.30,
        support_bias_init: float = -2.0,
        detach_support_gate: bool = False,
        prior_mode: str = "none",
        use_pred_stats: bool = True,
        use_decoder_feats: bool = True,
        use_gradient: bool = True,
        use_attention: bool = True,
        refiner_blocks: int = 3,
        refiner_hidden: int = 32,
        refine_iters: int = 2,
        residual_delta_max: float = 1.0,
        eta_init: float = 0.9,
        support_mode: str = "learned",
        enable_bglr: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.channels = tuple(int(c) for c in channels)
        self.abp_stride = int(abp_stride)
        self.refiner_stride = int(refiner_stride)
        self.refine_iters = int(refine_iters)
        self.default_support_mode = str(support_mode)
        self.enable_bglr = bool(enable_bglr)

        self.backbone = UNet3D(
            in_channels=in_channels,
            num_classes=num_classes,
            channels=self.channels,
        )
        self.abp = AdaptiveBoundaryBandProposal(
            in_channels=in_channels,
            num_classes=num_classes,
            feature_channels=self.backbone.feature_channels,
            abp_stride=abp_stride,
            branch_channels=abp_branch_channels,
            fusion_channels=abp_fusion_channels,
            dilated_channels=abp_dilated_channels,
            attention_channels=abp_attention_channels,
            attention_stride=attention_stride,
            boundary_gamma=boundary_gamma,
            attention_eps=attention_eps,
            uncertainty_threshold=uncertainty_threshold,
            support_bias_init=support_bias_init,
            detach_support_gate=detach_support_gate,
            prior_mode=prior_mode,
            use_pred_stats=use_pred_stats,
            use_decoder_feats=use_decoder_feats,
            use_gradient=use_gradient,
            use_attention=use_attention,
        )
        self.refiner = BandGatedLocalRefiner(
            num_classes=num_classes,
            attention_channels=abp_attention_channels,
            hidden_channels=refiner_hidden,
            num_blocks=refiner_blocks,
            max_steps=max(4, refine_iters),
            residual_delta_max=residual_delta_max,
            eta_init=eta_init,
        )

    def forward(
        self,
        x: torch.Tensor,
        coarse_only: bool = False,
        support_mode: Optional[str] = None,
        refine_iters: Optional[int] = None,
        return_aux: bool = False,
    ):
        mode = self.default_support_mode if support_mode is None else str(support_mode)
        if mode not in (
            "learned",
            "full",
            "uncertainty",
            "uncertainty_thresholded",
            "zero",
        ):
            raise ValueError(f"Unsupported support_mode: {mode}")

        f1, f_half, f_quarter, z_c = self.backbone(x)
        steps = self.refine_iters if refine_iters is None else int(refine_iters)
        if coarse_only:
            p_c = z_c.softmax(dim=1)
            zero_m = torch.zeros_like(p_c[:, :1])
            if return_aux:
                return p_c, p_c, zero_m, {"coarse_logits": z_c, "refined_logits": z_c}
            return p_c, p_c, zero_m

        m_abp, active, f_att_low, cues = self.abp(
            x, z_c, (f1, f_half, f_quarter), support_mode=mode, return_cues=return_aux
        )
        full_size = z_c.shape[2:]
        if (not self.enable_bglr) or steps <= 0:
            p_c = z_c.softmax(dim=1)
            m_full = _resize3d(m_abp, full_size)
            if return_aux:
                return (
                    p_c,
                    p_c,
                    m_full,
                    {
                        "coarse_logits": z_c,
                        "refined_logits": z_c,
                        "support_abp": m_abp,
                        "active_abp": active,
                        "cues": cues,
                    },
                )
            return p_c, p_c, m_full

        ref_size = tuple(max(2, int(v) // self.refiner_stride) for v in full_size)
        z_init_low = _resize3d(z_c, ref_size)
        m_ref = _resize3d(active, ref_size)
        ctx_low = self.refiner.psi_att(_resize3d(f_att_low, ref_size))
        supp_emb = self.refiner.psi_m(m_ref)

        z_low = z_init_low
        inter_logits = []
        etas = []
        for t in range(steps):
            z_low, _, eta = self.refiner.step(z_low, ctx_low, supp_emb, m_ref, t)
            if return_aux:
                inter_logits.append(z_c + _resize3d(z_low - z_init_low, full_size))
                etas.append(eta)

        delta_acc = _resize3d(z_low - z_init_low, full_size)
        z_r = z_c + delta_acc
        p_c = z_c.softmax(dim=1)
        p_r = z_r.softmax(dim=1)
        m_full = _resize3d(m_abp, full_size)
        if return_aux:
            return (
                p_c,
                p_r,
                m_full,
                {
                    "coarse_logits": z_c,
                    "refined_logits": z_r,
                    "support_abp": m_abp,
                    "active_abp": active,
                    "intermediate_logits": inter_logits,
                    "delta_acc_full": delta_acc,
                    "step_sizes": etas,
                    "cues": cues,
                },
            )
        return p_c, p_r, m_full
