from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist


def _surface(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    return mask & ~binary_erosion(mask, structure=np.ones((3, 3, 3)), border_value=0)


def dice(prediction: np.ndarray, reference: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=bool)
    reference = np.asarray(reference, dtype=bool)
    denominator = int(prediction.sum() + reference.sum())
    if denominator == 0:
        return 1.0
    return 2.0 * float(np.logical_and(prediction, reference).sum()) / denominator


def surface_distances(prediction, reference, spacing=(1.0, 1.0, 1.0)):
    pred_surface = _surface(prediction)
    ref_surface = _surface(reference)
    if not pred_surface.any() or not ref_surface.any():
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    distance_to_ref = distance_transform_edt(~ref_surface, sampling=spacing)
    distance_to_pred = distance_transform_edt(~pred_surface, sampling=spacing)
    return distance_to_ref[pred_surface], distance_to_pred[ref_surface]


def surface_metrics(prediction, reference, spacing=(1.0, 1.0, 1.0), tolerance=2.0):
    prediction = np.asarray(prediction, dtype=bool)
    reference = np.asarray(reference, dtype=bool)
    pred_empty = not prediction.any()
    ref_empty = not reference.any()
    if pred_empty and ref_empty:
        return {"hd95_mm": math.nan, "asd_mm": math.nan, "nsd": 1.0}
    if pred_empty or ref_empty:
        return {"hd95_mm": math.nan, "asd_mm": math.nan, "nsd": 0.0}
    pred_to_ref, ref_to_pred = surface_distances(prediction, reference, spacing)
    if pred_to_ref.size == 0 or ref_to_pred.size == 0:
        return {"hd95_mm": math.nan, "asd_mm": math.nan, "nsd": 0.0}
    combined = np.concatenate([pred_to_ref, ref_to_pred])
    nsd = (
        float((pred_to_ref <= tolerance).sum())
        + float((ref_to_pred <= tolerance).sum())
    ) / float(pred_to_ref.size + ref_to_pred.size)
    return {
        "hd95_mm": float(np.percentile(combined, 95)),
        "asd_mm": float(combined.mean()),
        "nsd": nsd,
    }


def volume_ml(mask: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    return float(np.asarray(mask, dtype=bool).sum()) * float(np.prod(spacing)) / 1000.0


def maximum_3d_diameter_mm(mask: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    points = np.argwhere(np.asarray(mask, dtype=bool)).astype(np.float64)
    if len(points) < 2:
        return 0.0
    points *= np.asarray(spacing, dtype=np.float64)[None, :]
    if len(points) >= 4:
        try:
            points = points[ConvexHull(points).vertices]
        except Exception:
            pass
    return float(pdist(points).max())


def case_metrics(prediction, reference, spacing=(1.0, 1.0, 1.0), tolerance=2.0):
    prediction = np.asarray(prediction, dtype=bool)
    reference = np.asarray(reference, dtype=bool)
    pred_volume = volume_ml(prediction, spacing)
    ref_volume = volume_ml(reference, spacing)
    volume_bias = pred_volume - ref_volume
    return {
        "dsc": dice(prediction, reference),
        **surface_metrics(prediction, reference, spacing, tolerance),
        "pred_empty": int(not prediction.any()),
        "ref_empty": int(not reference.any()),
        "volume_bias_ml": volume_bias,
        "ave_ml": abs(volume_bias),
        "rve_percent": 100.0 * abs(volume_bias) / ref_volume if ref_volume > 0 else math.nan,
        "max3d_de_mm": abs(
            maximum_3d_diameter_mm(prediction, spacing)
            - maximum_3d_diameter_mm(reference, spacing)
        ),
    }
