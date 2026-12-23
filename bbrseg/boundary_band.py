from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_sobel_kernels() -> torch.Tensor:
    smooth = torch.tensor([1.0, 2.0, 1.0])
    deriv = torch.tensor([-1.0, 0.0, 1.0])
    kernels = []
    for axis in range(3):
        vecs = [smooth, smooth, smooth]
        vecs[axis] = deriv
        kernels.append(torch.einsum("i,j,k->ijk", vecs[0], vecs[1], vecs[2]))
    return torch.stack(kernels, dim=0).unsqueeze(1) / 32.0


def _resize3d(x: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    target = (int(size[0]), int(size[1]), int(size[2]))
    if x.shape[2:] == target:
        return x
    return F.interpolate(x, size=target, mode="trilinear", align_corners=False)


def _conv_block(
    in_ch: int,
    out_ch: int,
    k: int = 3,
    dilation: int = 1,
    use_norm: bool = True,
) -> nn.Sequential:
    pad = (k // 2) * dilation
    layers = [
        nn.Conv3d(in_ch, out_ch, k, padding=pad, dilation=dilation, bias=not use_norm)
    ]
    if use_norm:
        layers.append(nn.InstanceNorm3d(out_ch, affine=True))
    layers.append(nn.LeakyReLU(0.01, inplace=True))
    return nn.Sequential(*layers)


class AdaptiveBoundaryBandProposal(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        feature_channels: Sequence[int],
        abp_stride: int = 4,
        branch_channels: int = 32,
        fusion_channels: int = 32,
        dilated_channels: int = 8,
        attention_channels: int = 32,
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
    ):
        super().__init__()
        if prior_mode not in ("none", "hard", "leaky", "additive"):
            raise ValueError(f"Unsupported prior_mode: {prior_mode}")
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.abp_stride = int(abp_stride)
        self.attention_channels = int(attention_channels)
        self.attention_stride = int(attention_stride)
        self.boundary_gamma = float(boundary_gamma)
        self.attention_eps = float(attention_eps)
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.detach_support_gate = bool(detach_support_gate)
        self.prior_mode = prior_mode
        self.use_pred_stats = bool(use_pred_stats)
        self.use_decoder_feats = bool(use_decoder_feats)
        self.use_gradient = bool(use_gradient)
        self.use_attention = bool(use_attention)

        f_multi_ch = sum(int(c) for c in feature_channels)
        stat_ch = self.num_classes + 3
        bch = int(branch_channels)
        fch = int(fusion_channels)
        dch = int(dilated_channels)

        self.E_F = nn.Sequential(
            _conv_block(f_multi_ch, bch, k=3),
            _conv_block(bch, bch, k=3),
        )
        self.E_P = nn.Sequential(
            _conv_block(stat_ch, bch, k=1, use_norm=False),
            _conv_block(bch, bch, k=3),
        )
        grad_mid = max(8, bch // 2)
        self.E_G = nn.Sequential(
            _conv_block(1, grad_mid, k=3, use_norm=False),
            _conv_block(grad_mid, bch, k=3),
        )

        self.phi_fuse = _conv_block(3 * bch, fch, k=1)
        self.dilated_branches = nn.ModuleList(
            [_conv_block(fch, dch, k=3, dilation=r) for r in (1, 2, 4)]
        )
        ms_ch = fch + 3 * dch
        self.phi_pred = nn.Sequential(
            _conv_block(ms_ch, fch, k=3),
            _conv_block(fch, max(8, fch // 2), k=3),
            nn.Conv3d(max(8, fch // 2), 1, 1),
        )
        nn.init.constant_(self.phi_pred[-1].bias, float(support_bias_init))

        self.psi_q = nn.Conv3d(self.num_classes, self.attention_channels, 1, bias=False)
        self.psi_k = nn.Conv3d(f_multi_ch, self.attention_channels, 1, bias=False)
        self.psi_v = nn.Conv3d(f_multi_ch, self.attention_channels, 1, bias=False)
        self.no_att_proj = nn.Conv3d(
            f_multi_ch, self.attention_channels, 1, bias=False
        )
        self.register_buffer("sobel_kernels", _make_sobel_kernels(), persistent=False)

    @staticmethod
    def _grid_size(full_size: Sequence[int], stride: int) -> Tuple[int, int, int]:
        return tuple(max(2, int(v) // stride) for v in full_size)

    def _prob_stats(
        self, p_full: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.num_classes == 2:
            p_fg = p_full[:, 1:2]
            u = torch.exp(-self.boundary_gamma * (p_fg - 0.5).square())
        else:
            ent = -(p_full * torch.log(p_full + 1e-6)).sum(dim=1, keepdim=True)
            u = ent / math.log(self.num_classes)
        u_dil = F.max_pool3d(u, kernel_size=3, stride=1, padding=1)
        u_tilde = F.avg_pool3d(u_dil, kernel_size=3, stride=1, padding=1)
        p_max = p_full.max(dim=1, keepdim=True).values
        return torch.cat((p_full, u, u_tilde, p_max), dim=1), u, u_tilde

    def _sobel_mag(self, x: torch.Tensor) -> torch.Tensor:
        kernels = self.sobel_kernels.to(device=x.device, dtype=x.dtype)
        rep = kernels.repeat(self.in_channels, 1, 1, 1, 1)
        grads = F.conv3d(x, rep, padding=1, groups=self.in_channels)
        b, _, d, h, w = grads.shape
        grads = grads.view(b, self.in_channels, 3, d, h, w)
        return grads.square().sum(dim=2).add(1e-12).sqrt().mean(dim=1, keepdim=True)

    def forward(
        self,
        x: torch.Tensor,
        z_c: torch.Tensor,
        features: Sequence[torch.Tensor],
        support_mode: str = "learned",
        return_cues: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        full_size = z_c.shape[2:]
        abp_size = self._grid_size(full_size, self.abp_stride)
        att_size = self._grid_size(full_size, self.attention_stride)

        p_full = z_c.softmax(dim=1)
        s_p_full, u_full, u_tilde_full = self._prob_stats(p_full)
        g_x_full = self._sobel_mag(x)

        s_p = _resize3d(s_p_full, abp_size)
        u_tilde = _resize3d(u_tilde_full, abp_size)
        g_x = _resize3d(g_x_full, abp_size)

        f1, f_half, f_quarter = features
        f_multi = torch.cat(
            (
                _resize3d(f_quarter, abp_size),
                _resize3d(f_half, abp_size),
                _resize3d(f1, abp_size),
            ),
            dim=1,
        )

        f_f = (
            self.E_F(f_multi)
            if self.use_decoder_feats
            else torch.zeros(
                (x.shape[0], self.E_P[-1][0].out_channels, *abp_size),
                device=x.device,
                dtype=f_multi.dtype,
            )
        )
        f_p = self.E_P(s_p) if self.use_pred_stats else torch.zeros_like(f_f)
        f_g = self.E_G(g_x) if self.use_gradient else torch.zeros_like(f_f)

        f_fuse = self.phi_fuse(torch.cat((f_f, f_p, f_g), dim=1))
        ms = [f_fuse] + [branch(f_fuse) for branch in self.dilated_branches]
        support_logits = self.phi_pred(torch.cat(ms, dim=1))

        if self.prior_mode == "additive":
            uc = u_tilde.float().clamp(1e-4, 1.0 - 1e-4)
            m_dyn = torch.sigmoid(
                support_logits.float() + 0.5 * torch.log(uc / (1.0 - uc))
            ).to(support_logits.dtype)
        else:
            m_dyn = torch.sigmoid(support_logits)
            if self.prior_mode == "hard":
                m_dyn = m_dyn * (u_tilde > 0.1).to(m_dyn.dtype)
            elif self.prior_mode == "leaky":
                m_dyn = m_dyn * (0.2 + 0.8 * u_tilde.clamp(0.0, 1.0)).to(m_dyn.dtype)

        if support_mode == "full":
            active = torch.ones_like(m_dyn)
        elif support_mode == "uncertainty":
            active = u_tilde.clamp(0.0, 1.0)
        elif support_mode == "uncertainty_thresholded":
            active = (u_tilde > self.uncertainty_threshold).to(u_tilde.dtype)
        elif support_mode == "zero":
            active = torch.zeros_like(m_dyn)
        else:
            active = m_dyn.detach() if self.detach_support_gate else m_dyn

        if self.use_attention:
            z_att = _resize3d(z_c, att_size)
            f_att_in = _resize3d(f_multi, att_size)
            m_att = _resize3d(active, att_size).clamp(0.0, 1.0)
            q = self.psi_q(z_att).flatten(2).transpose(1, 2)
            k = self.psi_k(f_att_in).flatten(2).transpose(1, 2)
            v = self.psi_v(f_att_in).flatten(2).transpose(1, 2)
            key_bias = torch.log(m_att.float().flatten(2) + self.attention_eps)
            scores = torch.bmm(q.float(), k.float().transpose(1, 2)) / math.sqrt(
                self.attention_channels
            )
            weights = torch.softmax(scores + key_bias, dim=-1).to(v.dtype)
            tokens = torch.bmm(weights, v)
            f_s = tokens.transpose(1, 2).reshape(
                z_c.shape[0], self.attention_channels, *att_size
            )
            f_att_low = f_s * m_att
        else:
            f_att_low = self.no_att_proj(_resize3d(f_multi, att_size)) * _resize3d(
                active, att_size
            )

        cues = (
            {
                "u": u_full,
                "u_tilde": u_tilde_full,
                "g_x": g_x_full,
                "support_logits": support_logits,
            }
            if return_cues
            else None
        )
        return m_dyn, active, f_att_low, cues
