from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bbrseg import BBRSegLoss, BBRSegModel
from bbrseg.config import load_config, loss_kwargs, model_kwargs
from bbrseg.engine import (
    mean_foreground_dice,
    predict_volume,
    set_seed,
    worker_seed,
)
from bbrseg.losses import CELoss, DiceLoss
from data import ManifestPatchDataset, ManifestVolumeDataset, load_manifest


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--support-mode",
        choices=("learned", "full", "uncertainty", "uncertainty_thresholded"),
        default="learned",
    )
    parser.add_argument("--uncertainty-threshold", type=float)
    parser.add_argument("--detach-support-gate", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def epoch_learning_rate(epoch, max_epochs, base_lr, warmup_epochs, power):
    if epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(max(1, max_epochs - warmup_epochs))
    return base_lr * max(0.0, 1.0 - progress) ** power


def validate(model, dataset, config, device, amp):
    model.eval()
    scores = []
    inference = config["inference"]
    for sample in dataset:
        probability = predict_volume(
            model,
            sample["image"],
            config["training"]["patch_size"],
            inference["overlap"],
            inference["sw_batch_size"],
            inference["blend_mode"],
            amp,
        )
        target = sample["label"].unsqueeze(0).to(device)
        score = mean_foreground_dice(probability, target)
        if math.isfinite(score):
            scores.append(score)
    return float(np.mean(scores)) if scores else float("nan")


def main():
    args = parse_args()
    config = load_config(args.config)
    set_seed(args.seed, deterministic=args.deterministic)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp = bool(config["training"]["automatic_mixed_precision"] and device.type == "cuda")

    manifest = args.manifest or resolve_path(Path(config["data"]["manifest"]))
    train_records = load_manifest(manifest, "train")
    val_records = load_manifest(manifest, "val")
    data = config["data"]
    training = config["training"]
    common_dataset = {
        "data_root": args.data_root,
        "num_classes": config["model"]["num_classes"],
        "target_spacing": data["target_spacing"],
        "label_spec": data["label_spec"],
    }
    train_dataset = ManifestPatchDataset(
        train_records,
        patch_size=training["patch_size"],
        foreground_probability=training["foreground_patch_probability"],
        augment=True,
        **common_dataset,
    )
    val_dataset = ManifestVolumeDataset(val_records, **common_dataset)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        num_workers=int(training["num_workers"]),
        pin_memory=device.type == "cuda",
        drop_last=True,
        worker_init_fn=worker_seed,
        generator=generator,
    )

    config["model"]["support_mode"] = args.support_mode
    if args.uncertainty_threshold is not None:
        config["model"]["uncertainty_threshold"] = float(args.uncertainty_threshold)
    if args.detach_support_gate:
        config["model"]["detach_support_gate"] = True
    kwargs = model_kwargs(config)
    model = BBRSegModel(**kwargs).to(device)
    objective = BBRSegLoss(**loss_kwargs(config)).to(device)
    coarse_dice = DiceLoss(config["loss"]["dice_smooth"])
    coarse_ce = CELoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(training["learning_rate"]),
        momentum=float(training["momentum"]),
        nesterov=bool(training["nesterov"]),
        weight_decay=float(training["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump({**config, "run_seed": args.seed}, handle, indent=2)
        handle.write("\n")

    best_dice = -1.0
    history = []
    max_epochs = int(training["max_epochs"])
    for epoch in range(max_epochs):
        model.train()
        learning_rate = epoch_learning_rate(
            epoch,
            max_epochs,
            float(training["learning_rate"]),
            int(training["warmup_epochs"]),
            float(training["poly_power"]),
        )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        coarse_only = epoch < int(training["coarse_warmup_epochs"])
        epoch_losses = []
        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                p_c, p_r, m_dyn = model(images, coarse_only=coarse_only)
                if coarse_only:
                    loss = coarse_dice(p_c, labels) + float(
                        config["loss"]["lambda_ce"]
                    ) * coarse_ce(p_c, labels)
                else:
                    loss, _ = objective(p_c, p_r, labels, m_dyn)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training["gradient_clip_norm"])
            )
            scaler.step(optimizer)
            scaler.update()
            epoch_losses.append(float(loss.detach()))

        val_dice = validate(model, val_dataset, config, device, amp)
        record = {
            "epoch": epoch + 1,
            "learning_rate": learning_rate,
            "train_loss": float(np.mean(epoch_losses)),
            "val_dice": val_dice,
            "coarse_only": coarse_only,
        }
        history.append(record)
        print(json.dumps(record))
        with (args.output_dir / "history.json").open("w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
            handle.write("\n")

        checkpoint = {
            "epoch": epoch + 1,
            "seed": args.seed,
            "config": config,
            "model_kwargs": kwargs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_dice": val_dice,
        }
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(checkpoint, args.output_dir / "best.pt")
        if (epoch + 1) % int(training["checkpoint_every"]) == 0:
            torch.save(checkpoint, args.output_dir / f"epoch_{epoch + 1:04d}.pt")


if __name__ == "__main__":
    main()
