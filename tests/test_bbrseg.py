from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bbrseg import BBRSegLoss, BBRSegModel
from bbrseg.config import load_config, model_kwargs
from bbrseg.metrics import case_metrics
from scripts.evaluate import summarize


def test_binary_forward_backward():
    model = BBRSegModel(in_channels=1, num_classes=2)
    loss_fn = BBRSegLoss()
    x = torch.randn(1, 1, 32, 64, 64)
    y = torch.zeros(1, 2, 32, 64, 64)
    y[:, 0] = 1.0
    y[:, 0, 8:24, 16:48, 16:48] = 0.0
    y[:, 1, 8:24, 16:48, 16:48] = 1.0

    p_c, p_r, m_dyn, aux = model(x, return_aux=True)
    assert p_c.shape == (1, 2, 32, 64, 64)
    assert p_r.shape == (1, 2, 32, 64, 64)
    assert m_dyn.shape == (1, 1, 32, 64, 64)
    assert len(aux["intermediate_logits"]) == 2

    loss, items = loss_fn(p_c, p_r, y, m_dyn)
    assert torch.isfinite(loss)
    assert "total" in items
    loss.backward()


def test_multiclass_and_support_modes():
    model = BBRSegModel(in_channels=4, num_classes=4)
    x = torch.randn(1, 4, 32, 64, 64)
    for mode in ("learned", "full", "uncertainty", "uncertainty_thresholded"):
        p_c, p_r, m_dyn = model(x, support_mode=mode)
        assert p_c.shape == (1, 4, 32, 64, 64)
        assert p_r.shape == (1, 4, 32, 64, 64)
        assert m_dyn.shape == (1, 1, 32, 64, 64)


def test_all_configs_load_and_build():
    for cfg_path in sorted((ROOT / "configs").glob("*.json")):
        cfg = load_config(cfg_path)
        kwargs = model_kwargs(cfg)
        assert kwargs["attention_eps"] == 1e-6
        assert kwargs["detach_support_gate"] is False
        model = BBRSegModel(**kwargs)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        assert 31.0 < params_m < 32.5


def test_checkpoint_support_mode_roundtrip(tmp_path):
    cfg = load_config(ROOT / "configs" / "edc_binary.json")
    cfg["model"]["support_mode"] = "uncertainty_thresholded"
    cfg["model"]["uncertainty_threshold"] = 0.35
    kwargs = model_kwargs(cfg)
    model = BBRSegModel(**kwargs)
    ckpt_path = tmp_path / "support_ctrl.pt"
    torch.save(
        {
            "config": cfg,
            "model_kwargs": kwargs,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    restored_kwargs = loaded.get("model_kwargs") or model_kwargs(loaded["config"])
    restored = BBRSegModel(**restored_kwargs)
    restored.load_state_dict(loaded["model_state_dict"], strict=True)
    assert restored.default_support_mode == "uncertainty_thresholded"
    assert restored.abp.uncertainty_threshold == 0.35


def test_metrics_empty_mask_rules():
    empty = np.zeros((16, 16, 16), dtype=bool)
    non_empty = np.zeros((16, 16, 16), dtype=bool)
    non_empty[4:12, 4:12, 4:12] = True

    both_empty = case_metrics(empty, empty)
    assert both_empty["dsc"] == 1.0
    assert both_empty["nsd"] == 1.0
    assert math.isnan(both_empty["hd95_mm"])
    assert both_empty["pred_empty"] == 1 and both_empty["ref_empty"] == 1

    pred_only_empty = case_metrics(empty, non_empty)
    assert pred_only_empty["dsc"] == 0.0
    assert pred_only_empty["nsd"] == 0.0
    assert math.isnan(pred_only_empty["hd95_mm"])
    assert pred_only_empty["pred_empty"] == 1 and pred_only_empty["ref_empty"] == 0

    normal = case_metrics(non_empty, non_empty)
    assert normal["dsc"] == 1.0
    assert normal["nsd"] == 1.0
    assert normal["hd95_mm"] == 0.0

    rows = [
        {"case_id": "c1", "target": "fg", **normal},
        {"case_id": "c2", "target": "fg", **pred_only_empty},
        {"case_id": "c3", "target": "fg", **both_empty},
    ]
    summary = summarize(rows)["fg"]
    assert summary["counts"]["n_total"] == 3
    assert summary["counts"]["n_valid_hd95"] == 1
    assert summary["counts"]["n_valid_nsd"] == 3
    assert summary["counts"]["n_empty_prediction"] == 2
    assert summary["counts"]["n_empty_reference"] == 1
    assert summary["counts"]["n_both_empty"] == 1
