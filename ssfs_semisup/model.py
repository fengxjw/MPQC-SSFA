"""Build the segmenter, update the EMA teacher and extract labeled class prototypes."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .network import SeismicUPerNet


def build_segmenter(channels, classes=6):
    if channels["architecture"] != "upernet_resnet18":
        raise ValueError("Only the reported architecture is supported")
    model = SeismicUPerNet(classes)
    model.ssfs_architecture = channels["architecture"]
    return model


def forward_logits_features(model, inputs):
    return model.forward_with_features(inputs)


def classification_prefixes(model: torch.nn.Module) -> tuple[str, ...]:
    return tuple(getattr(model, "classification_prefixes", ("classifier.",)))


def representation_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    prefixes = classification_prefixes(model)
    return {
        name: value
        for name, value in model.state_dict().items()
        if not name.startswith(prefixes)
    }


def make_ema_teacher(student: torch.nn.Module) -> torch.nn.Module:
    teacher = deepcopy(student)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


@torch.no_grad()
def update_ema_teacher(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    decay: float,
    global_step: int | None = None,
) -> float:
    if not 0.0 <= decay < 1.0:
        raise ValueError("EMA decay must be within [0, 1)")
    effective = float(decay)
    if global_step is not None:
        effective = min(effective, 1.0 - 1.0 / max(1, int(global_step) + 1))
    for teacher_parameter, student_parameter in zip(
        teacher.parameters(), student.parameters(), strict=True
    ):
        teacher_parameter.mul_(effective).add_(
            student_parameter.detach(), alpha=1.0 - effective
        )
    for teacher_buffer, student_buffer in zip(
        teacher.buffers(), student.buffers(), strict=True
    ):
        teacher_buffer.copy_(student_buffer)
    return effective


@torch.no_grad()
def build_class_prototypes(
    model: torch.nn.Module,
    loader,
    classes: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    sums: torch.Tensor | None = None
    counts = torch.zeros(classes, device=device, dtype=torch.float64)
    for inputs, labels, weights, *_ in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        weights = weights.to(device)
        _, features = forward_logits_features(model, inputs)
        features = F.normalize(features.float(), dim=1)
        if sums is None:
            sums = torch.zeros(classes, features.shape[1], device=device, dtype=torch.float64)
        for class_id in range(classes):
            selected = (labels == class_id) & (weights > 0.0)
            if selected.any():
                vectors = features.permute(0, 2, 3, 1)[selected]
                sums[class_id] += vectors.double().sum(dim=0)
                counts[class_id] += selected.sum()
    if sums is None:
        raise ValueError("Prototype loader produced no batches")
    prototypes = sums / counts.clamp_min(1.0)[:, None]
    prototypes = F.normalize(prototypes.float(), dim=1)
    return prototypes, counts.float()
