from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


def _conv_norm_act(in_ch: int, out_ch: int, k: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, k, padding=k // 2, bias=False),
        nn.InstanceNorm3d(out_ch, affine=True),
        nn.LeakyReLU(0.01, inplace=True),
    )


class MaskedResidualBlock3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.transform = nn.Sequential(
            _conv_norm_act(channels, channels, k=3),
            _conv_norm_act(channels, channels, k=1),
        )

    def forward(self, hidden: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        return hidden + support * self.transform(hidden)


class BandGatedLocalRefiner(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        attention_channels: int = 32,
        hidden_channels: int = 32,
        num_blocks: int = 3,
        max_steps: int = 4,
        residual_delta_max: float = 1.0,
        eta_init: float = 0.9,
    ):
        super().__init__()
        self.residual_delta_max = float(residual_delta_max)
        ctx_ch = max(1, hidden_channels // 2)
        rem = hidden_channels - ctx_ch
        state_ch = max(1, rem // 2)
        supp_ch = hidden_channels - ctx_ch - state_ch

        self.psi_z = nn.Conv3d(num_classes, state_ch, 1)
        self.psi_m = nn.Conv3d(1, supp_ch, 1)
        self.psi_att = nn.Conv3d(attention_channels, ctx_ch, 1)
        self.blocks = nn.ModuleList(
            [MaskedResidualBlock3D(hidden_channels) for _ in range(num_blocks)]
        )
        self.xi = nn.Conv3d(hidden_channels, num_classes, 1)
        nn.init.zeros_(self.xi.weight)
        nn.init.zeros_(self.xi.bias)

        eta_c = float(min(max(eta_init, 1e-4), 1.0 - 1e-4))
        self.alpha = nn.Parameter(
            torch.full(
                (int(max_steps),),
                math.log(eta_c / (1.0 - eta_c)),
                dtype=torch.float32,
            )
        )

    def step(
        self,
        z_low: torch.Tensor,
        ctx_low: torch.Tensor,
        supp_emb: torch.Tensor,
        m_low: torch.Tensor,
        step_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = torch.cat((self.psi_z(z_low), ctx_low, supp_emb), dim=1)
        for blk in self.blocks:
            h = blk(h, m_low)
        delta = self.residual_delta_max * torch.tanh(self.xi(h))
        eta = torch.sigmoid(self.alpha[min(int(step_idx), self.alpha.numel() - 1)])
        return z_low + eta * m_low * delta, delta, eta
