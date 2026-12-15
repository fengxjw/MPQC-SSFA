"""Common geometry, student perturbations and alignment of the six teacher views."""

from __future__ import annotations

from typing import Any

import torch


def _shift_lateral(values: torch.Tensor, shift: int, fill: float) -> torch.Tensor:
    if shift == 0:
        return values
    output = torch.full_like(values, fill)
    if shift > 0:
        output[..., shift:, :] = values[..., :-shift, :]
    else:
        output[..., :shift, :] = values[..., -shift:, :]
    return output


def _apply_geometry(
    values: torch.Tensor,
    flip: bool,
    shift: int,
    fill: float,
) -> torch.Tensor:
    output = torch.flip(values, dims=(-2,)) if flip else values
    return _shift_lateral(output, shift, fill)


def _local_mask(inputs: torch.Tensor, fraction: float) -> torch.Tensor:
    if fraction <= 0.0:
        return inputs
    height, width = inputs.shape[-2:]
    mask_height = max(1, int(height * fraction**0.5))
    mask_width = max(1, int(width * fraction**0.5))
    top = int(torch.randint(0, max(1, height - mask_height + 1), (), device=inputs.device))
    left = int(torch.randint(0, max(1, width - mask_width + 1), (), device=inputs.device))
    output = inputs.clone()
    output[..., top : top + mask_height, left : left + mask_width] = 0.0
    return output


def augment_training_batch(
    batch: tuple[torch.Tensor, ...], config: dict[str, Any]
) -> dict[str, torch.Tensor]:
    inputs, supervised, supervised_weight, pseudo, pseudo_weight, section_index = batch[:6]
    window_start = batch[6] if len(batch) > 6 else torch.zeros_like(section_index)
    window_height = (
        batch[7] if len(batch) > 7 else torch.full_like(section_index, inputs.shape[-2])
    )
    probability = float(config.get("crossline_flip_probability", 0.5))
    flip = bool(float(torch.rand((), device=inputs.device)) < probability)
    maximum_shift = int(config.get("maximum_lateral_shift", 0))
    shift = (
        int(torch.randint(-maximum_shift, maximum_shift + 1, (), device=inputs.device))
        if maximum_shift > 0
        else 0
    )
    teacher_inputs = _apply_geometry(inputs, flip, shift, 0.0)
    supervised = _apply_geometry(supervised, flip, shift, -1)
    supervised_weight = _apply_geometry(supervised_weight, flip, shift, 0.0)
    pseudo = _apply_geometry(pseudo, flip, shift, -1)
    pseudo_weight = _apply_geometry(pseudo_weight, flip, shift, 0.0)
    scale_range = config.get("amplitude_scale", [1.0, 1.0])
    low, high = float(scale_range[0]), float(scale_range[1])
    scale = low + (high - low) * torch.rand((inputs.shape[0], 1, 1, 1), device=inputs.device)
    student_inputs = teacher_inputs * scale
    noise_std = float(config.get("strong_noise_std", 0.0))
    if noise_std > 0.0:
        student_inputs = student_inputs + torch.randn_like(student_inputs) * noise_std
    student_inputs = _local_mask(student_inputs, float(config.get("local_mask_fraction", 0.0)))
    return {
        "student_inputs": student_inputs,
        "teacher_inputs": teacher_inputs,
        "supervised": supervised,
        "supervised_weight": supervised_weight,
        "pseudo": pseudo,
        "pseudo_weight": pseudo_weight,
        "section_index": section_index,
        "window_start": window_start,
        "window_height": window_height,
    }


def make_tta_view(inputs: torch.Tensor, view: int) -> tuple[torch.Tensor, bool, float]:
    """Return a weak, invertible TTA view and its inverse metadata."""
    patterns = (
        (False, 1.00),
        (True, 1.00),
        (False, 0.97),
        (True, 1.03),
        (False, 1.03),
        (True, 0.97),
    )
    flip, scale = patterns[view % len(patterns)]
    values = inputs * scale
    if flip:
        values = torch.flip(values, dims=(-2,))
    return values, flip, scale


def invert_tta(values: torch.Tensor, flip: bool) -> torch.Tensor:
    return torch.flip(values, dims=(-2,)) if flip else values
