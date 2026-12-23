from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bbrseg import BBRSegModel
from bbrseg.config import load_config, model_kwargs
from bbrseg.engine import predict_volume, set_seed
from bbrseg.metrics import case_metrics
from data import ManifestVolumeDataset, load_manifest


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument(
        "--support-mode",
        choices=("learned", "full", "uncertainty", "uncertainty_thresholded"),
    )
    parser.add_argument("--uncertainty-threshold", type=float)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def target_masks(class_map: np.ndarray, config):
    derived = config["data"]["label_spec"].get("derived_targets")
    if derived:
        return {
            name: np.isin(class_map, [int(value) for value in classes])
            for name, classes in derived.items()
        }
    return {"foreground": class_map > 0}


def summarize(rows):
    summary = {}
    excluded = {"case_id", "target", "pred_empty", "ref_empty"}
    metrics = [key for key in rows[0] if key not in excluded]
    for target in sorted({row["target"] for row in rows}):
        subset = [row for row in rows if row["target"] == target]
        n_total = len(subset)
        n_empty_pred = sum(int(row.get("pred_empty", 0)) for row in subset)
        n_empty_ref = sum(int(row.get("ref_empty", 0)) for row in subset)
        n_both_empty = sum(
            1
            for row in subset
            if int(row.get("pred_empty", 0)) and int(row.get("ref_empty", 0))
        )
        entry = {
            "counts": {
                "n_total": n_total,
                "n_valid_hd95": sum(
                    1 for row in subset if math.isfinite(float(row["hd95_mm"]))
                ),
                "n_valid_asd": sum(
                    1 for row in subset if math.isfinite(float(row["asd_mm"]))
                ),
                "n_valid_nsd": sum(
                    1 for row in subset if math.isfinite(float(row["nsd"]))
                ),
                "n_empty_prediction": n_empty_pred,
                "n_empty_reference": n_empty_ref,
                "n_both_empty": n_both_empty,
            }
        }
        for metric in metrics:
            values = np.asarray([float(row[metric]) for row in subset], dtype=float)
            values = values[np.isfinite(values)]
            entry[metric] = {
                "mean": float(values.mean()) if values.size else math.nan,
                "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "n": int(values.size),
            }
        summary[target] = entry
    return summary


def main():
    args = parse_args()
    config = load_config(args.config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    seed = int(checkpoint.get("seed", config["experiment"]["seeds"][0]))
    set_seed(seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp = bool(config["training"]["automatic_mixed_precision"] and device.type == "cuda")

    kwargs = dict(
        checkpoint.get("model_kwargs")
        or model_kwargs(checkpoint.get("config", config))
    )
    if args.support_mode is not None:
        kwargs["support_mode"] = args.support_mode
    if args.uncertainty_threshold is not None:
        kwargs["uncertainty_threshold"] = float(args.uncertainty_threshold)
    model = BBRSegModel(**kwargs).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    manifest = args.manifest or resolve_path(Path(config["data"]["manifest"]))
    records = load_manifest(manifest, args.split)
    dataset = ManifestVolumeDataset(
        records,
        data_root=args.data_root,
        num_classes=config["model"]["num_classes"],
        target_spacing=config["data"]["target_spacing"],
        label_spec=config["data"]["label_spec"],
    )
    inference = config["inference"]
    spacing_dhw = tuple(reversed(config["data"]["target_spacing"]))
    rows = []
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
        prediction = probability.argmax(dim=1)[0].cpu().numpy()
        reference = sample["label"].argmax(dim=0).numpy()
        predicted_targets = target_masks(prediction, config)
        reference_targets = target_masks(reference, config)
        for target, predicted_mask in predicted_targets.items():
            rows.append(
                {
                    "case_id": sample["case_id"],
                    "target": target,
                    **case_metrics(
                        predicted_mask,
                        reference_targets[target],
                        spacing=spacing_dhw,
                        tolerance=float(inference["nsd_tolerance_mm"]),
                    ),
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "case_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summarize(rows), handle, indent=2, allow_nan=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
