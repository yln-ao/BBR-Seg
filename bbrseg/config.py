from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def load_config(path: str | Path) -> Dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    validate_config(config)
    return config


def validate_config(config: Dict[str, Any]) -> None:
    required = {"experiment", "model", "training", "loss", "data", "inference"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Missing configuration sections: {sorted(missing)}")

    model = config["model"]
    if int(model["num_classes"]) < 2:
        raise ValueError("model.num_classes must be at least 2")
    if len(model["encoder_channels"]) < 5:
        raise ValueError("model.encoder_channels must contain at least five levels")

    training = config["training"]
    patch_size = tuple(int(v) for v in training["patch_size"])
    if len(patch_size) != 3 or any(v < 32 or v % 32 != 0 for v in patch_size):
        raise ValueError("training.patch_size must be three positive multiples of 32")
    if int(training["batch_size"]) < 1:
        raise ValueError("training.batch_size must be positive")
    if int(training["refinement_steps"]) < 0:
        raise ValueError("training.refinement_steps must be non-negative")


def model_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    model = config["model"]
    training = config["training"]
    return {
        "in_channels": int(model["in_channels"]),
        "num_classes": int(model["num_classes"]),
        "channels": tuple(int(value) for value in model["encoder_channels"]),
        "abp_stride": int(model.get("abp_stride", 4)),
        "refiner_stride": int(model.get("refiner_stride", 4)),
        "abp_branch_channels": int(model.get("abp_branch_channels", 32)),
        "abp_fusion_channels": int(model.get("abp_fusion_channels", 32)),
        "abp_dilated_channels": int(model.get("abp_dilated_channels", 8)),
        "abp_attention_channels": int(model.get("abp_attention_channels", 32)),
        "attention_stride": int(model.get("attention_stride", 8)),
        "boundary_gamma": float(model.get("boundary_gamma", 100.0)),
        "attention_eps": float(model.get("attention_eps", 1e-6)),
        "uncertainty_threshold": float(model.get("uncertainty_threshold", 0.30)),
        "support_bias_init": float(model.get("support_bias_init", -2.0)),
        "detach_support_gate": bool(model.get("detach_support_gate", False)),
        "refiner_blocks": int(model.get("refiner_blocks", 3)),
        "refiner_hidden": int(model.get("refiner_hidden", 32)),
        "refine_iters": int(training.get("refinement_steps", 2)),
        "residual_delta_max": float(model.get("residual_delta_max", 1.0)),
        "eta_init": float(model.get("eta_init", 0.9)),
        "support_mode": str(model.get("support_mode", "learned")),
    }


def loss_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    loss = config["loss"]
    return {
        "lambda_ce": float(loss["lambda_ce"]),
        "lambda_sdf": float(loss["lambda_sdf"]),
        "lambda_aux": float(loss["lambda_aux"]),
        "lambda_band": float(loss["lambda_band"]),
        "lambda_sp": float(loss["lambda_sp"]),
        "band_radius": int(loss["band_radius"]),
        "tau_s": float(loss["sdf_temperature"]),
        "smooth": float(loss["dice_smooth"]),
    }
