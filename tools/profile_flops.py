from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bbrseg import BBRSegModel


def count_module_gflops(
    model: BBRSegModel,
    x: torch.Tensor,
    coarse_only: bool = False,
    refine_iters: int = 2,
):
    buckets = {
        "backbone": 0.0,
        "abp_encoding": 0.0,
        "abp_attention": 0.0,
        "bglr_init": 0.0,
        "bglr_steps": 0.0,
    }
    handles = []

    def classify(name: str) -> str:
        if name.startswith("backbone"):
            return "backbone"
        if name.startswith("abp.psi_") or name.startswith("abp.no_att_proj"):
            return "abp_attention"
        if name.startswith("abp"):
            return "abp_encoding"
        if name.startswith("refiner.psi_att") or name.startswith("refiner.psi_m"):
            return "bglr_init"
        return "bglr_steps"

    def make_conv_hook(bucket: str):
        def hook(mod, inp, out):
            out_vox = float(out[0, 0].numel())
            c_in = mod.in_channels // mod.groups
            k_ops = float(math.prod(mod.kernel_size))
            buckets[bucket] += out_vox * mod.out_channels * c_in * k_ops * out.shape[0]

        return hook

    def make_convt_hook(bucket: str):
        def hook(mod, inp, out):
            in_vox = float(inp[0][0, 0].numel())
            c_in = mod.in_channels // mod.groups
            k_ops = float(math.prod(mod.kernel_size))
            buckets[bucket] += in_vox * mod.out_channels * c_in * k_ops * inp[0].shape[0]

        return hook

    for name, m in model.named_modules():
        if isinstance(m, nn.Conv3d):
            handles.append(m.register_forward_hook(make_conv_hook(classify(name))))
        elif isinstance(m, nn.ConvTranspose3d):
            handles.append(m.register_forward_hook(make_convt_hook(classify(name))))

    with torch.no_grad():
        model(x, coarse_only=coarse_only, refine_iters=refine_iters)
    for h in handles:
        h.remove()

    if not coarse_only:
        in_vox = float(x[0, 0].numel())
        buckets["abp_encoding"] += in_vox * model.in_channels * 3.0 * 27.0 * x.shape[0]
        if model.abp.use_attention:
            att_n = math.prod(max(2, s // model.abp.attention_stride) for s in x.shape[2:])
            buckets["abp_attention"] += 2.0 * (att_n ** 2) * model.abp.attention_channels * x.shape[0]

    gflops = {k: 2.0 * v / 1e9 for k, v in buckets.items()}
    total = sum(gflops.values())
    return total, gflops


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-channels", type=int, default=1)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--patch-size", type=int, nargs=3, default=(128, 128, 128))
    parser.add_argument("--refine-iters", type=int, default=2)
    args = parser.parse_args()

    model = BBRSegModel(
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        refine_iters=args.refine_iters,
    ).eval()
    x = torch.zeros(1, args.in_channels, *args.patch_size)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    backbone_params = sum(p.numel() for p in model.backbone.parameters()) / 1e6
    abp_params = sum(p.numel() for p in model.abp.parameters()) / 1e6
    bglr_params = sum(p.numel() for p in model.refiner.parameters()) / 1e6

    g0, _ = count_module_gflops(model, x, coarse_only=True, refine_iters=0)
    gt, parts = count_module_gflops(
        model, x, coarse_only=False, refine_iters=args.refine_iters
    )

    report = {
        "input_shape": [1, args.in_channels, *args.patch_size],
        "refine_iters": args.refine_iters,
        "params_M": {
            "total": round(total_params, 3),
            "backbone": round(backbone_params, 3),
            "abp": round(abp_params, 3),
            "bglr": round(bglr_params, 3),
        },
        "gflops": {
            "backbone": round(g0, 2),
            "abp_sobel_and_encoding": round(parts["abp_encoding"], 2),
            "abp_attention": round(parts["abp_attention"], 2),
            "bglr": round(parts["bglr_init"] + parts["bglr_steps"], 2),
            "total": round(gt, 2),
            "overhead_pct": round((gt - g0) / g0 * 100.0, 2),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
