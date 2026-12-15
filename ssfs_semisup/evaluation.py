"""Confusion counts and recognition measures (equations 14-15)."""

from __future__ import annotations

from typing import Any

import numpy as np


def confusion_matrix(
    targets: np.ndarray, predictions: np.ndarray, classes: int, valid: np.ndarray | None = None
) -> np.ndarray:
    targets = np.asarray(targets).reshape(-1)
    predictions = np.asarray(predictions).reshape(-1)
    selected = (
        (targets >= 0) & (targets < classes) & (predictions >= 0) & (predictions < classes)
    )
    if valid is not None:
        selected &= np.asarray(valid).reshape(-1).astype(bool)
    encoded = targets[selected].astype(np.int64) * classes + predictions[selected].astype(
        np.int64
    )
    return np.bincount(encoded, minlength=classes * classes).reshape(classes, classes)


def metrics_from_confusion(matrix: np.ndarray) -> dict[str, Any]:
    matrix = np.asarray(matrix, dtype=np.float64)
    true_positive = np.diag(matrix)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    union = support + predicted - true_positive
    iou = np.divide(true_positive, union, out=np.zeros_like(true_positive), where=union > 0)
    recall = np.divide(
        true_positive, support, out=np.zeros_like(true_positive), where=support > 0
    )
    return {
        "pixel_miou": float(iou.mean()),
        "pixel_pa": float(true_positive.sum() / max(matrix.sum(), 1.0)),
        "pixel_mca": float(recall.mean()),
        "per_class_iou": iou.tolist(),
        "per_class_recall": recall.tolist(),
        "support": support.astype(int).tolist(),
        "confusion_matrix": matrix.astype(int).tolist(),
    }
