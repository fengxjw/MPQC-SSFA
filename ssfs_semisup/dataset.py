"""Normalize from D and extract overlapping windows with padded locations excluded."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


def compute_train_statistics(
    seismic: np.ndarray,
    indices: Iterable[int],
    sample_size: int = 200_000,
    seed: int = 20260804,
) -> dict[str, float]:
    indices = tuple(int(index) for index in indices)
    if not indices:
        raise ValueError("Cannot compute statistics from an empty section set")
    values: list[np.ndarray] = []
    total = 0
    value_sum = 0.0
    square_sum = 0.0
    rng = np.random.default_rng(seed)
    per_section = max(1, math.ceil(sample_size / len(indices)))
    for index in indices:
        section = np.asarray(seismic[int(index)], dtype=np.float64)
        flat = section.reshape(-1)
        total += flat.size
        value_sum += float(flat.sum())
        square_sum += float(np.square(flat).sum())
        take = min(flat.size, per_section)
        values.append(flat[rng.choice(flat.size, take, replace=False)])
    if total <= 0:
        raise ValueError("Cannot compute statistics from an empty section set")
    sample = np.concatenate(values)
    if len(sample) > sample_size:
        sample = sample[rng.choice(len(sample), sample_size, replace=False)]
    mean = value_sum / total
    std = max((square_sum / total - mean * mean) ** 0.5, 1e-8)
    q25, median, q75 = np.quantile(sample, [0.25, 0.5, 0.75])
    return {
        "mean": float(mean),
        "std": float(std),
        "median": float(median),
        "robust_scale": float(max((q75 - q25) / 1.349, 1e-8)),
        "count": float(total),
    }


def _pad_section(
    values: np.ndarray,
    output_height: int,
    output_width: int,
    fill: float,
) -> np.ndarray:
    output = np.full((output_height, output_width), fill, dtype=values.dtype)
    output[: values.shape[0], : values.shape[1]] = values
    return output


def _window_starts(length: int, window_size: int, step: int) -> list[tuple[int, int]]:
    if window_size <= 0 or step <= 0:
        raise ValueError("window_size and window_step must be positive")
    if window_size >= length:
        return [(0, length)]
    starts = list(range(0, length - window_size + 1, step))
    last_start = starts[-1]
    if last_start + window_size < length:
        # Non-overlapping windows advance by one full step and may end short;
        # overlapping windows use a right-aligned final crop for full coverage.
        final_start = last_start + step if step >= window_size else length - window_size
        if final_start > last_start:
            starts.append(final_start)
    return [(int(start), int(min(window_size, length - start))) for start in starts]


class SemiSupervisedSectionDataset(Dataset):
    """Whole-inline dataset with sparse labels and an optional pseudo bank."""

    def __init__(
        self,
        seismic: np.ndarray | str | Path,
        indices: Iterable[int],
        sparse_labels: np.ndarray | str | Path,
        statistics: dict[str, float],
        output_multiple: int = 8,
        pseudo_labels: np.ndarray | str | Path | None = None,
        pseudo_weights: np.ndarray | str | Path | None = None,
        window_size: int | None = None,
        window_step: int | None = None,
    ) -> None:
        self.seismic = (
            np.load(seismic, mmap_mode="r") if isinstance(seismic, (str, Path)) else seismic
        )
        self.sparse_labels = (
            np.load(sparse_labels, mmap_mode="r")
            if isinstance(sparse_labels, (str, Path))
            else sparse_labels
        )
        if tuple(self.seismic.shape) != tuple(self.sparse_labels.shape):
            raise ValueError("Seismic and sparse labels must have identical shapes")
        self.indices = tuple(int(index) for index in indices)
        self.mean = float(statistics["mean"])
        self.std = max(float(statistics["std"]), 1e-8)
        self.output_multiple = int(output_multiple)
        configured_size = int(window_size or 0)
        configured_step = int(window_step or configured_size or 0)
        self.window_output_height = configured_size if configured_size > 0 else None
        if configured_size > 0:
            self.windows = _window_starts(
                self.seismic.shape[1], configured_size, configured_step
            )
        else:
            self.windows = [(0, int(self.seismic.shape[1]))]
        self.samples = tuple(
            (int(index), int(start), int(size))
            for index in self.indices
            for start, size in self.windows
        )
        self.pseudo_labels = None
        self.pseudo_weights = None
        self.set_pseudo_bank(pseudo_labels, pseudo_weights)

    def set_pseudo_bank(
        self,
        pseudo_labels: np.ndarray | str | Path | None,
        pseudo_weights: np.ndarray | str | Path | None,
    ) -> None:
        if (pseudo_labels is None) != (pseudo_weights is None):
            raise ValueError("Pseudo labels and pseudo weights must be provided together")
        if pseudo_labels is None:
            self.pseudo_labels = self.pseudo_weights = None
            return
        self.pseudo_labels = (
            np.load(pseudo_labels, mmap_mode="r")
            if isinstance(pseudo_labels, (str, Path))
            else pseudo_labels
        )
        self.pseudo_weights = (
            np.load(pseudo_weights, mmap_mode="r")
            if isinstance(pseudo_weights, (str, Path))
            else pseudo_weights
        )
        if tuple(self.pseudo_labels.shape) != tuple(self.seismic.shape):
            raise ValueError("Pseudo labels do not match seismic shape")
        if tuple(self.pseudo_weights.shape) != tuple(self.seismic.shape):
            raise ValueError("Pseudo weights do not match seismic shape")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, position: int):
        section_index, window_start, window_height = self.samples[position]
        section = np.asarray(
            self.seismic[section_index, window_start : window_start + window_height],
            dtype=np.float32,
        )
        height, width = section.shape
        target_height = max(height, int(self.window_output_height or 0))
        padded_height = math.ceil(target_height / self.output_multiple) * self.output_multiple
        padded_width = math.ceil(width / self.output_multiple) * self.output_multiple
        inputs = np.zeros((1, padded_height, padded_width), dtype=np.float32)
        inputs[0, :height, :width] = (section - self.mean) / self.std
        supervised = _pad_section(
            np.asarray(
                self.sparse_labels[section_index, window_start : window_start + window_height],
                dtype=np.int64,
            ),
            padded_height,
            padded_width,
            -1,
        )
        supervised_weight = (supervised >= 0).astype(np.float32)
        if self.pseudo_labels is None:
            pseudo = np.full((padded_height, padded_width), -1, dtype=np.int64)
            pseudo_weight = np.zeros((padded_height, padded_width), dtype=np.float32)
        else:
            pseudo = _pad_section(
                np.asarray(
                    self.pseudo_labels[
                        section_index, window_start : window_start + window_height
                    ],
                    dtype=np.int64,
                ),
                padded_height,
                padded_width,
                -1,
            )
            pseudo_weight = _pad_section(
                np.asarray(
                    self.pseudo_weights[
                        section_index, window_start : window_start + window_height
                    ],
                    dtype=np.float32,
                ),
                padded_height,
                padded_width,
                0.0,
            )
        # Human labels take precedence over pseudo labels.
        pseudo_weight[supervised >= 0] = 0.0
        return (
            torch.from_numpy(inputs),
            torch.from_numpy(supervised),
            torch.from_numpy(supervised_weight),
            torch.from_numpy(pseudo),
            torch.from_numpy(pseudo_weight),
            torch.tensor(section_index, dtype=torch.long),
            torch.tensor(window_start, dtype=torch.long),
            torch.tensor(window_height, dtype=torch.long),
        )


class ValidationSectionDataset(Dataset):
    def __init__(
        self,
        seismic: np.ndarray | str | Path,
        labels: np.ndarray | str | Path,
        indices: Iterable[int],
        statistics: dict[str, float],
        output_multiple: int = 8,
        window_size: int | None = None,
        window_step: int | None = None,
    ) -> None:
        self.base = SemiSupervisedSectionDataset(
            seismic,
            indices,
            labels,
            statistics,
            output_multiple=output_multiple,
            window_size=window_size,
            window_step=window_step,
        )

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        inputs, labels, weights, _, _, section_index, _, _ = self.base[index]
        return inputs, labels, weights, section_index
