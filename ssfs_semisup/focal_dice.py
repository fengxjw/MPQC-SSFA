"""Weighted focal and Dice terms over pixels with valid labels (equations 7-9)."""

import torch
from torch.nn import functional as F


def segmentation_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    method: str,
    class_weights: torch.Tensor | None = None,
    focal_gamma: float = 2.0,
    sample_mask: torch.Tensor | None = None,
    pixel_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    valid = targets >= 0
    if sample_mask is not None:
        if sample_mask.shape != targets.shape:
            raise ValueError("Balanced sampling mask must match segmentation targets")
        valid &= sample_mask.bool()
    if pixel_weights is not None:
        if pixel_weights.shape != targets.shape:
            raise ValueError("Pixel weights must match segmentation targets")
        if not torch.isfinite(pixel_weights).all() or torch.any(pixel_weights < 0.0):
            raise ValueError("Pixel weights must be finite and non-negative")
        weights = pixel_weights.to(logits.dtype) * valid.to(logits.dtype)
    else:
        weights = valid.to(logits.dtype)
    weight_sum = weights.sum()
    if float(weight_sum.detach().cpu()) <= 0.0:
        raise ValueError("Segmentation loss requires positive valid pixel weight")
    safe_targets = targets.clamp_min(0)
    probabilities = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(safe_targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2)
    one_hot = one_hot.to(probabilities.dtype) * valid[:, None]
    weighted_one_hot = one_hot * weights[:, None]
    masked_probabilities = probabilities * weights[:, None]
    intersection = (masked_probabilities * one_hot).sum(dim=(0, 2, 3))
    denominator = masked_probabilities.sum(dim=(0, 2, 3)) + weighted_one_hot.sum(dim=(0, 2, 3))
    present = weighted_one_hot.sum(dim=(0, 2, 3)) > 0
    dice = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))[present].mean()
    if method == "focal_dice":
        log_probabilities = F.log_softmax(logits, dim=1)
        target_log_probability = log_probabilities.gather(1, safe_targets[:, None]).squeeze(1)
        target_probability = target_log_probability.exp()
        focal = -((1.0 - target_probability) ** focal_gamma) * target_log_probability
        return (focal * weights).sum() / weight_sum + dice
    raise ValueError(f"Unsupported segmentation loss: {method}")
