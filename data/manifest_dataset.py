from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from monai.transforms import Compose, Rand3DElasticd, RandAffined, RandFlipd
from torch.utils.data import Dataset


def load_manifest(path: str | Path, split: str) -> List[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "splits" not in payload or split not in payload["splits"]:
        raise ValueError(f"Split '{split}' is absent from {path}")
    records = payload["splits"][split]
    for record in records:
        if not {"case_id", "images", "label"}.issubset(record):
            raise ValueError("Each manifest record needs case_id, images, and label")
    return records


def _resample_reference(image: sitk.Image, spacing: Sequence[float]) -> sitk.Image:
    output_spacing = tuple(float(value) for value in spacing)
    input_spacing = image.GetSpacing()
    input_size = image.GetSize()
    output_size = [
        max(1, int(round(size * source / target)))
        for size, source, target in zip(input_size, input_spacing, output_spacing)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(output_spacing)
    resampler.SetSize(output_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0.0)
    resampler.SetInterpolator(sitk.sitkLinear)
    return resampler.Execute(image)


def _resample_to(image: sitk.Image, reference: sitk.Image, is_label: bool) -> sitk.Image:
    return sitk.Resample(
        image,
        reference,
        sitk.Transform(),
        sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear,
        0.0,
        image.GetPixelID(),
    )


def _zscore(channel: np.ndarray) -> np.ndarray:
    finite = np.isfinite(channel)
    values = channel[finite]
    if values.size == 0:
        return np.zeros_like(channel, dtype=np.float32)
    mean = float(values.mean())
    std = float(values.std())
    normalized = (channel - mean) / max(std, 1e-6)
    normalized[~finite] = 0.0
    return normalized.astype(np.float32)


def _map_labels(label: np.ndarray, label_spec: Dict[str, Any], num_classes: int) -> np.ndarray:
    mode = str(label_spec["mode"]).lower()
    if mode == "binary":
        foreground = label_spec.get("foreground_labels")
        if foreground is None:
            mapped = label > 0
        else:
            mapped = np.isin(label, [int(value) for value in foreground])
        return mapped.astype(np.int64)

    if mode == "multiclass":
        mapped = np.zeros_like(label, dtype=np.int64)
        label_map = {int(key): int(value) for key, value in label_spec["label_map"].items()}
        unknown = set(np.unique(label).astype(int)).difference(label_map)
        if unknown:
            raise ValueError(f"Unmapped labels encountered: {sorted(unknown)}")
        for source, target in label_map.items():
            mapped[label == source] = target
        if int(mapped.max()) >= int(num_classes):
            raise ValueError("Mapped label exceeds model.num_classes")
        return mapped

    raise ValueError(f"Unsupported label mode: {mode}")


def _pad_to_patch(image: torch.Tensor, label: torch.Tensor, patch_size: Sequence[int]):
    pads = []
    for current, target in reversed(list(zip(image.shape[-3:], patch_size))):
        total = max(0, int(target) - int(current))
        pads.extend([total // 2, total - total // 2])
    if any(pads):
        image = F.pad(image, pads)
        label = F.pad(label, pads)
    return image, label


def _crop_patch(
    image: torch.Tensor,
    label: torch.Tensor,
    patch_size: Sequence[int],
    foreground_probability: float,
):
    image, label = _pad_to_patch(image, label, patch_size)
    spatial = image.shape[-3:]
    foreground = label[0] > 0
    use_foreground = foreground.any() and torch.rand(()) < foreground_probability
    if use_foreground:
        coordinates = foreground.nonzero(as_tuple=False)
        center = coordinates[torch.randint(len(coordinates), (1,)).item()]
    else:
        center = torch.tensor(
            [torch.randint(0, int(size), (1,)).item() for size in spatial]
        )

    starts = []
    for axis, (size, patch) in enumerate(zip(spatial, patch_size)):
        start = int(center[axis]) - int(patch) // 2
        starts.append(min(max(start, 0), int(size) - int(patch)))
    slices = tuple(slice(start, start + int(width)) for start, width in zip(starts, patch_size))
    return image[(slice(None), *slices)], label[(slice(None), *slices)]


class _ManifestBase(Dataset):
    def __init__(
        self,
        records: Iterable[Dict[str, Any]],
        data_root: str | Path,
        num_classes: int,
        target_spacing=(1.0, 1.0, 1.0),
        label_spec: Dict[str, Any] | None = None,
    ) -> None:
        self.records = list(records)
        self.data_root = Path(data_root)
        self.num_classes = int(num_classes)
        self.target_spacing = tuple(float(value) for value in target_spacing)
        self.label_spec = label_spec or {"mode": "binary"}

    def __len__(self) -> int:
        return len(self.records)

    def _resolve(self, relative_path: str) -> Path:
        path = (self.data_root / relative_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def _load(self, index: int):
        record = self.records[index]
        image_paths = [self._resolve(path) for path in record["images"]]
        label_path = self._resolve(record["label"])

        source_images = [sitk.ReadImage(str(path), sitk.sitkFloat32) for path in image_paths]
        reference = _resample_reference(source_images[0], self.target_spacing)
        channels = [
            sitk.GetArrayFromImage(_resample_to(image, reference, is_label=False))
            for image in source_images
        ]
        image = np.stack([_zscore(channel) for channel in channels], axis=0)

        source_label = sitk.ReadImage(str(label_path))
        label = sitk.GetArrayFromImage(
            _resample_to(source_label, reference, is_label=True)
        )
        label = _map_labels(label, self.label_spec, self.num_classes)
        return (
            torch.from_numpy(image).float(),
            torch.from_numpy(label).long().unsqueeze(0),
            str(record["case_id"]),
        )


class ManifestPatchDataset(_ManifestBase):
    def __init__(
        self,
        *args,
        patch_size=(128, 128, 128),
        foreground_probability: float = 0.5,
        augment: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.patch_size = tuple(int(value) for value in patch_size)
        self.foreground_probability = float(foreground_probability)
        self.augment = bool(augment)
        self.transforms = Compose(
            [
                RandAffined(
                    keys=("image", "label"),
                    prob=0.4,
                    rotate_range=(0.26, 0.26, 0.26),
                    scale_range=(0.2, 0.2, 0.2),
                    mode=("bilinear", "nearest"),
                    padding_mode="zeros",
                ),
                Rand3DElasticd(
                    keys=("image", "label"),
                    prob=0.2,
                    sigma_range=(5.0, 8.0),
                    magnitude_range=(50.0, 150.0),
                    mode=("bilinear", "nearest"),
                    padding_mode="zeros",
                ),
                RandFlipd(keys=("image", "label"), prob=0.5, spatial_axis=0),
                RandFlipd(keys=("image", "label"), prob=0.5, spatial_axis=1),
                RandFlipd(keys=("image", "label"), prob=0.5, spatial_axis=2),
            ]
        )

    def __getitem__(self, index: int):
        image, label, case_id = self._load(index)
        image, label = _crop_patch(
            image,
            label,
            self.patch_size,
            self.foreground_probability,
        )
        sample = {"image": image, "label": label}
        if self.augment:
            sample = self.transforms(sample)
        class_map = sample["label"][0].round().long().clamp(0, self.num_classes - 1)
        sample["label"] = F.one_hot(
            class_map,
            num_classes=self.num_classes,
        ).permute(3, 0, 1, 2).float()
        sample["case_id"] = case_id
        return sample


class ManifestVolumeDataset(_ManifestBase):
    def __getitem__(self, index: int):
        image, label, case_id = self._load(index)
        class_map = label[0]
        one_hot = F.one_hot(
            class_map,
            num_classes=self.num_classes,
        ).permute(3, 0, 1, 2).float()
        return {"image": image, "label": one_hot, "case_id": case_id}
