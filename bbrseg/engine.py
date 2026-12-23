from __future__ import annotations

import random
from typing import Sequence

import numpy as np
import torch
from monai.inferers import sliding_window_inference


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def worker_seed(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def mean_foreground_dice(probability: torch.Tensor, target: torch.Tensor) -> float:
    prediction = probability.argmax(dim=1)
    reference = target.argmax(dim=1)
    scores = []
    for class_index in range(1, probability.shape[1]):
        pred_class = prediction == class_index
        ref_class = reference == class_index
        if not ref_class.any():
            continue
        intersection = (pred_class & ref_class).sum().float()
        denominator = pred_class.sum().float() + ref_class.sum().float()
        scores.append((2.0 * intersection / denominator.clamp_min(1.0)).item())
    return float(np.mean(scores)) if scores else float("nan")


@torch.no_grad()
def predict_volume(
    model,
    image: torch.Tensor,
    patch_size: Sequence[int],
    overlap: float,
    sw_batch_size: int,
    blend_mode: str,
    amp: bool,
):
    device = next(model.parameters()).device
    image = image.unsqueeze(0).to(device)

    def predictor(patch):
        with torch.amp.autocast(
            device_type=device.type, enabled=amp and device.type == "cuda"
        ):
            _, refined, _ = model(patch)
        return refined

    return sliding_window_inference(
        inputs=image,
        roi_size=tuple(int(value) for value in patch_size),
        sw_batch_size=int(sw_batch_size),
        predictor=predictor,
        overlap=float(overlap),
        mode=str(blend_mode),
        padding_mode="constant",
        cval=0.0,
    )
