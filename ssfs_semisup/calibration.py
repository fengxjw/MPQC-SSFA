"""Fit temperature on manually labeled training pixels before a refresh."""

from __future__ import annotations

import torch
from torch.nn import functional as F


@torch.no_grad()
def fit_temperature_grid(
    logits: torch.Tensor,
    targets: torch.Tensor,
    minimum: float = 0.5,
    maximum: float = 3.0,
    steps: int = 51,
) -> tuple[float, float]:
    valid = targets >= 0
    if not valid.any():
        raise ValueError("Temperature calibration requires valid targets")
    values = logits.permute(0, 2, 3, 1)[valid].float()
    labels = targets[valid].long()
    best_temperature = 1.0
    best_nll = float("inf")
    for temperature in torch.linspace(minimum, maximum, steps, device=logits.device):
        nll = float(F.cross_entropy(values / temperature, labels).cpu())
        if nll < best_nll:
            best_nll = nll
            best_temperature = float(temperature.cpu())
    return best_temperature, best_nll
