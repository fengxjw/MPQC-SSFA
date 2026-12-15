"""Combine manual, pseudo-label, consistency, prototype and balance terms (equation 13)."""

from __future__ import annotations

from .ablation_runtime import apply_training_weights

from typing import Any

import torch
from torch.nn import functional as F

from .focal_dice import segmentation_loss


def _zero(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def _has_weight(targets: torch.Tensor, weights: torch.Tensor) -> bool:
    return bool(torch.any((targets >= 0) & (weights > 0.0)).detach().cpu())


def _weighted_kl(
    student_logits: torch.Tensor,
    teacher_probabilities: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    per_pixel = F.kl_div(
        F.log_softmax(student_logits, dim=1),
        teacher_probabilities.detach(),
        reduction="none",
    ).sum(dim=1)
    denominator = weights.sum().clamp_min(1e-8)
    return (per_pixel * weights).sum() / denominator


def _prototype_loss(
    features: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    prototypes: torch.Tensor | None,
    temperature: float,
) -> torch.Tensor:
    if prototypes is None or not _has_weight(targets, weights):
        return _zero(features)
    normalized = F.normalize(features.float(), dim=1)
    logits = torch.einsum("bchw,kc->bkhw", normalized, F.normalize(prototypes.float(), dim=1))
    logits = logits / max(float(temperature), 1e-6)
    per_pixel = F.cross_entropy(logits, targets.clamp_min(0), reduction="none")
    valid_weight = weights * (targets >= 0)
    return (per_pixel * valid_weight).sum() / valid_weight.sum().clamp_min(1e-8)


def semi_supervised_loss(
    student_logits: torch.Tensor,
    student_features: torch.Tensor,
    teacher_probabilities: torch.Tensor,
    supervised_targets: torch.Tensor,
    supervised_weights: torch.Tensor,
    pseudo_targets: torch.Tensor,
    pseudo_weights: torch.Tensor,
    config: dict[str, Any],
    unlabeled_scale: float,
    prototypes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    training = config["training"]
    weights = training["loss_weights"]
    pseudo_weights = apply_training_weights(pseudo_targets, pseudo_weights, config)
    focal_gamma = float(training.get("focal_gamma", 2.0))
    supervised = _zero(student_logits)
    if _has_weight(supervised_targets, supervised_weights):
        supervised = segmentation_loss(
            student_logits,
            supervised_targets,
            "focal_dice",
            focal_gamma=focal_gamma,
            pixel_weights=supervised_weights,
        )
    pseudo = _zero(student_logits)
    if _has_weight(pseudo_targets, pseudo_weights):
        pseudo = segmentation_loss(
            student_logits,
            pseudo_targets,
            "focal_dice",
            focal_gamma=focal_gamma,
            pixel_weights=pseudo_weights,
        )
    consistency = _zero(student_logits)
    consistency_weights = pseudo_weights * (pseudo_targets >= 0)
    if float(consistency_weights.sum().detach().cpu()) > 0.0:
        consistency = _weighted_kl(student_logits, teacher_probabilities, consistency_weights)
    prototype = _prototype_loss(
        student_features,
        pseudo_targets,
        pseudo_weights,
        prototypes,
        float(training.get("prototype_temperature", 0.2)),
    )
    balance = _zero(student_logits)
    if (
        float(weights["balance"]) > 0.0
        and float(consistency_weights.sum().detach().cpu()) > 0.0
    ):
        probability = torch.softmax(student_logits, dim=1)
        observed = (probability * consistency_weights[:, None]).sum(dim=(0, 2, 3))
        observed = observed / observed.sum().clamp_min(1e-8)
        target = torch.as_tensor(
            training.get(
                "balance_target", [1.0 / student_logits.shape[1]] * student_logits.shape[1]
            ),
            device=student_logits.device,
            dtype=observed.dtype,
        )
        target = target / target.sum().clamp_min(1e-8)
        balance = F.kl_div(observed.clamp_min(1e-8).log(), target, reduction="sum")
    total = float(weights["supervised"]) * supervised + float(unlabeled_scale) * (
        float(weights["pseudo"]) * pseudo
        + float(weights["consistency"]) * consistency
        + float(weights["prototype"]) * prototype
        + float(weights["balance"]) * balance
    )
    return total, {
        "total": float(total.detach().cpu()),
        "supervised": float(supervised.detach().cpu()),
        "pseudo": float(pseudo.detach().cpu()),
        "consistency": float(consistency.detach().cpu()),
        "prototype": float(prototype.detach().cpu()),
        "balance": float(balance.detach().cpu()),
        "supervised_pixels": float(
            ((supervised_targets >= 0) & (supervised_weights > 0)).sum().cpu()
        ),
        "pseudo_pixels": float(((pseudo_targets >= 0) & (pseudo_weights > 0)).sum().cpu()),
    }
