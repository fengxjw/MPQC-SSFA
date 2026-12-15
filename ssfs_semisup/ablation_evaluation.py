"""Whole sections for V selection, window averaging for final metrics."""

import math
import numpy as np
import torch
from .dataset import _window_starts


def input_tensor(section, normalization, multiple, device):
    h, w = section.shape
    out = np.zeros(
        (1, 1, math.ceil(h / multiple) * multiple, math.ceil(w / multiple) * multiple),
        np.float32,
    )
    out[0, 0, :h, :w] = (np.asarray(section, dtype=np.float32) - normalization["mean"]) / max(
        normalization["std"], 1e-8
    )
    return torch.from_numpy(out).to(device)


@torch.inference_mode()
def predict_section(
    model, section, normalization, device, mode="window", size=256, step=128, multiple=32
):
    h, w = section.shape
    windows = [(0, h)] if mode == "whole" else _window_starts(h, size, step)
    total = np.zeros((6, h, w), np.float32)
    coverage = np.zeros((h, 1), np.float32)
    for start, length in windows:
        x = input_tensor(section[start : start + length], normalization, multiple, device)
        p = torch.softmax(model(x).float(), dim=1)[0, :, :length, :w].cpu().numpy()
        total[:, start : start + length] += p
        coverage[start : start + length] += 1
    if np.any(coverage == 0):
        raise ValueError("Inference windows leave uncovered pixels")
    return total / coverage[None]
