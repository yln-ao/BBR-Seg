import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, pred, target):
        class_indices = range(1, pred.shape[1]) if pred.shape[1] > 1 else range(1)
        scores = []
        for class_index in class_indices:
            probability = pred[:, class_index].reshape(-1)
            label = target[:, class_index].reshape(-1)
            if label.sum() < 1e-6:
                continue
            intersection = (probability * label).sum()
            scores.append(
                (2.0 * intersection + self.smooth)
                / (probability.sum() + label.sum() + self.smooth)
            )
        if not scores:
            return pred.sum() * 0.0
        return 1.0 - torch.stack(scores).mean()


class CELoss(nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = float(eps)

    def forward(self, pred, target):
        log_pred = torch.log(pred.clamp(min=self.eps))
        return -(target * log_pred).sum(dim=1).mean()


class SDFGuidedLoss(nn.Module):
    def __init__(self, tau_s=0.15, eps=1e-7):
        super().__init__()
        self.tau_s = float(tau_s)
        self.eps = float(eps)

    @staticmethod
    def _compute_sdf_weights(target, tau_s, eps=1e-7):
        device = target.device
        target_np = target.detach().cpu().numpy()
        batch_size, num_classes = target_np.shape[:2]
        weights = np.zeros_like(target_np, dtype=np.float32)
        valid = np.zeros((batch_size, num_classes), dtype=np.bool_)

        for batch_index in range(batch_size):
            for class_index in range(num_classes):
                mask = target_np[batch_index, class_index] > 0.5
                if not mask.any() or mask.all():
                    continue
                valid[batch_index, class_index] = True
                inside_distance = distance_transform_edt(mask)
                outside_distance = distance_transform_edt(~mask)
                sdf = np.where(mask, -inside_distance, outside_distance)
                normalized = sdf / (np.abs(sdf).max() + eps)
                weights[batch_index, class_index] = np.exp(-np.abs(normalized) / tau_s)

        return (
            torch.from_numpy(weights).to(device=device, dtype=target.dtype),
            torch.from_numpy(valid).to(device=device),
        )

    def forward(self, pred, target):
        weights, valid = self._compute_sdf_weights(target, self.tau_s, self.eps)
        log_pred = torch.log(pred.clamp(min=self.eps))
        class_losses = -(weights * target * log_pred).flatten(2).sum(dim=2)

        voxel_count = pred.shape[2] * pred.shape[3] * pred.shape[4]
        valid_count = valid.sum(dim=1)
        sample_losses = (
            class_losses.sum(dim=1) / valid_count.clamp_min(1) / voxel_count
        )
        valid_samples = valid_count > 0
        if not valid_samples.any():
            return pred.sum() * 0.0
        return sample_losses[valid_samples].mean()


class BBRSegLoss(nn.Module):
    def __init__(
        self,
        lambda_ce=1.0,
        lambda_sdf=0.5,
        lambda_aux=0.4,
        lambda_band=0.1,
        lambda_sp=0.01,
        band_radius=2,
        tau_s=0.15,
        smooth=1e-5,
    ):
        super().__init__()
        self.lambda_ce = float(lambda_ce)
        self.lambda_sdf = float(lambda_sdf)
        self.lambda_aux = float(lambda_aux)
        self.lambda_band = float(lambda_band)
        self.lambda_sp = float(lambda_sp)
        self.band_radius = int(band_radius)
        self.dice = DiceLoss(smooth=smooth)
        self.ce = CELoss()
        self.sdf = SDFGuidedLoss(tau_s=tau_s)

    def _single_class_band(self, foreground):
        radius = max(0, self.band_radius)
        if radius == 0:
            return foreground
        kernel_size = 2 * radius + 1
        pad = (radius, radius, radius, radius, radius, radius)
        padded = F.pad(foreground, pad, mode="constant", value=0.0)
        dilated = F.max_pool3d(padded, kernel_size=kernel_size, stride=1)
        eroded = 1.0 - F.max_pool3d(1.0 - padded, kernel_size=kernel_size, stride=1)
        return (dilated - eroded).clamp(0.0, 1.0)

    def _gt_boundary_band(self, target):
        foreground_classes = target[:, 1:] if target.shape[1] > 1 else target[:, :1]
        bands = [
            self._single_class_band(foreground_classes[:, index : index + 1])
            for index in range(foreground_classes.shape[1])
        ]
        if not bands:
            return torch.zeros_like(target[:, :1])
        return torch.stack(bands, dim=0).amax(dim=0)

    def _support_losses(self, m_dyn, target):
        if m_dyn is None or (self.lambda_band <= 0.0 and self.lambda_sp <= 0.0):
            zero = target.sum() * 0.0
            return zero, zero
        if m_dyn.shape[2:] != target.shape[2:]:
            m_dyn = F.interpolate(
                m_dyn,
                size=target.shape[2:],
                mode="trilinear",
                align_corners=False,
            )
        gt_band = self._gt_boundary_band(target).to(
            dtype=m_dyn.dtype, device=m_dyn.device
        )
        with torch.autocast(device_type=m_dyn.device.type, enabled=False):
            band_loss = F.binary_cross_entropy(
                m_dyn.float().clamp(min=1e-7, max=1.0 - 1e-7),
                gt_band.float(),
            )
        sparsity_loss = m_dyn.mean()
        return band_loss, sparsity_loss

    def forward(self, p_c, p_r, target, m_dyn=None):
        coarse_dice = self.dice(p_c, target)
        coarse_ce = self.ce(p_c, target)
        coarse_loss = coarse_dice + self.lambda_ce * coarse_ce

        refined_dice = self.dice(p_r, target)
        refined_ce = self.ce(p_r, target)
        refined_sdf = (
            self.sdf(p_r, target) if self.lambda_sdf > 0.0 else p_r.sum() * 0.0
        )
        main_loss = (
            refined_dice
            + self.lambda_ce * refined_ce
            + self.lambda_sdf * refined_sdf
        )

        band_loss, sparsity_loss = self._support_losses(m_dyn, target)
        total_loss = (
            main_loss
            + self.lambda_aux * coarse_loss
            + self.lambda_band * band_loss
            + self.lambda_sp * sparsity_loss
        )
        loss_dict = {
            "total": total_loss.item(),
            "main": main_loss.item(),
            "coarse": coarse_loss.item(),
            "dice_r": refined_dice.item(),
            "ce_r": refined_ce.item(),
            "sdf_r": refined_sdf.item(),
            "band": band_loss.item(),
            "sp": sparsity_loss.item(),
            "dice_c": coarse_dice.item(),
            "ce_c": coarse_ce.item(),
        }
        return total_loss, loss_dict
