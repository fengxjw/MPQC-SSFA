"""Select nonadjacent training inlines from amplitude descriptors only (Table 1)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .io import atomic_json


@dataclass(frozen=True)
class SplitManifest:
    section_count: int
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    guard_indices: tuple[int, ...]
    labeled_indices: tuple[int, ...]
    unlabeled_indices: tuple[int, ...]
    labeled_ratio: float
    selection_seed: int
    selection_method: str = "seismic_information_non_adjacent"
    minimum_labeled_section_gap: int = 1
    validation_blocks: tuple[tuple[int, int], ...] = ()

    def validate(self) -> None:
        groups = {
            "train": set(self.train_indices),
            "validation": set(self.validation_indices),
            "guard": set(self.guard_indices),
            "labeled": set(self.labeled_indices),
            "unlabeled": set(self.unlabeled_indices),
        }
        valid = set(range(self.section_count))
        if any(not values <= valid for values in groups.values()):
            raise ValueError("Split contains an out-of-range section")
        if groups["train"] & groups["validation"] or groups["train"] & groups["guard"]:
            raise ValueError("Train, validation, and guard sections must be disjoint")
        if groups["validation"] & groups["guard"]:
            raise ValueError("Validation and guard sections must be disjoint")
        if groups["labeled"] | groups["unlabeled"] != groups["train"]:
            raise ValueError("Labeled and unlabeled sets must partition the train set")
        if groups["labeled"] & groups["unlabeled"]:
            raise ValueError("Labeled and unlabeled sets overlap")
        if self.minimum_labeled_section_gap < 0:
            raise ValueError("minimum_labeled_section_gap must be non-negative")
        labeled = sorted(groups["labeled"])
        if any(
            right - left <= self.minimum_labeled_section_gap
            for left, right in zip(labeled, labeled[1:])
        ):
            raise ValueError("Labeled sections violate the configured minimum gap")

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": 2,
            "section_count": self.section_count,
            "train_indices": list(self.train_indices),
            "validation_indices": list(self.validation_indices),
            "guard_indices": list(self.guard_indices),
            "labeled_indices": list(self.labeled_indices),
            "unlabeled_indices": list(self.unlabeled_indices),
            "labeled_ratio": self.labeled_ratio,
            "selection_seed": self.selection_seed,
            "selection_method": self.selection_method,
            "minimum_labeled_section_gap": self.minimum_labeled_section_gap,
            "validation_blocks": [list(block) for block in self.validation_blocks],
            "selection_uses_human_labels": False,
        }


def _maximum_non_adjacent_count(indices: set[int], minimum_gap: int) -> int:
    count = 0
    last_selected: int | None = None
    for index in sorted(indices):
        if last_selected is None or index - last_selected > minimum_gap:
            count += 1
            last_selected = index
    return count


def compute_seismic_information_embeddings(
    seismic: np.ndarray,
    indices: Iterable[int],
    grid_size: int = 4,
) -> np.ndarray:
    """Build label-free, section-level descriptors for acquisition ranking.

    The descriptors use only seismic amplitudes: robust moments, gradient energy,
    histogram entropy, and coarse pooled mean/std values. They are deliberately
    compact so preparation can run from a memory-mapped training array.
    """
    selected = tuple(int(index) for index in indices)
    if not selected:
        raise ValueError("Cannot describe an empty section set")
    grid = max(1, int(grid_size))
    rows: list[np.ndarray] = []
    for index in selected:
        section = np.asarray(seismic[index], dtype=np.float32)
        finite = np.nan_to_num(section, copy=True)
        mean = float(finite.mean())
        std = max(float(finite.std()), 1e-6)
        normalized = (finite - mean) / std
        q10, q50, q90 = np.quantile(normalized, [0.10, 0.50, 0.90])
        grad_row = (
            float(np.abs(np.diff(normalized, axis=0)).mean())
            if normalized.shape[0] > 1
            else 0.0
        )
        grad_col = (
            float(np.abs(np.diff(normalized, axis=1)).mean())
            if normalized.shape[1] > 1
            else 0.0
        )
        histogram, _ = np.histogram(normalized, bins=16, range=(-4.0, 4.0), density=False)
        probability = histogram.astype(np.float64) / max(float(histogram.sum()), 1.0)
        entropy = float(
            -(probability[probability > 0] * np.log(probability[probability > 0])).sum()
        )
        pooled: list[float] = []
        row_edges = np.linspace(0, normalized.shape[0], grid + 1, dtype=int)
        col_edges = np.linspace(0, normalized.shape[1], grid + 1, dtype=int)
        for r in range(grid):
            for c in range(grid):
                tile = normalized[
                    row_edges[r] : row_edges[r + 1], col_edges[c] : col_edges[c + 1]
                ]
                if tile.size == 0:
                    pooled.extend((0.0, 0.0))
                else:
                    pooled.extend((float(tile.mean()), float(tile.std())))
        rows.append(
            np.asarray([q10, q50, q90, grad_row, grad_col, entropy, *pooled], dtype=np.float32)
        )
    return np.stack(rows, axis=0)


def select_labeled_sections(
    train_indices: list[int] | tuple[int, ...] | np.ndarray,
    section_count: int,
    ratio: float,
    seed: int,
    embeddings: np.ndarray | None = None,
    spatial_weight: float = 1.0,
    minimum_gap: int = 1,
    labels: np.ndarray | None = None,
    selection_method: str = "seismic_information_non_adjacent",
) -> tuple[int, ...]:
    indices = np.asarray(sorted({int(value) for value in train_indices}), dtype=np.int64)
    if indices.size == 0:
        raise ValueError("Cannot select labels from an empty train set")
    if not 0.0 < ratio <= 1.0:
        raise ValueError("ratio must be within (0, 1]")
    if int(minimum_gap) < 0:
        raise ValueError("minimum_gap must be non-negative")
    del spatial_weight, section_count
    target = min(len(indices), max(1, math.ceil(len(indices) * float(ratio))))
    available = {int(index) for index in indices}
    capacity = _maximum_non_adjacent_count(available, int(minimum_gap))
    if target > capacity:
        raise ValueError(
            f"Cannot select {target} non-adjacent sections from this train pool; "
            f"the maximum with minimum_gap={minimum_gap} is {capacity}"
        )
    if selection_method == "seismic_information_non_adjacent":
        if embeddings is None:
            raise ValueError("Seismic-information selection requires embeddings")
        descriptors = np.asarray(embeddings, dtype=np.float64)
        if descriptors.ndim != 2 or descriptors.shape[0] != len(indices):
            raise ValueError("embeddings must have one row per candidate section")
        centered = descriptors - np.nanmedian(descriptors, axis=0, keepdims=True)
        scale = np.nanpercentile(np.abs(centered), 75, axis=0)
        scale = np.maximum(np.nan_to_num(scale, nan=1.0), 1e-6)
        normalized = np.nan_to_num(centered / scale, nan=0.0, posinf=0.0, neginf=0.0)
        information = np.linalg.norm(normalized, axis=1)
        rng = np.random.default_rng(int(seed))
        selected: list[int] = []
        available = {int(index) for index in indices}
        selected_rows: list[int] = []
        while len(selected) < target:
            candidates = []
            for candidate in sorted(available):
                next_available = {
                    index for index in available if abs(index - candidate) > int(minimum_gap)
                }
                if (
                    _maximum_non_adjacent_count(next_available, int(minimum_gap))
                    < target - len(selected) - 1
                ):
                    continue
                row = int(np.searchsorted(indices, candidate))
                if selected_rows:
                    diversity = float(
                        np.min(
                            np.linalg.norm(normalized[row] - normalized[selected_rows], axis=1)
                        )
                    )
                else:
                    diversity = 0.0
                gain = 0.35 * float(information[row]) + 0.65 * diversity
                gain += 0.01 * float(rng.random())
                candidates.append((gain, candidate, next_available, row))
            if not candidates:
                raise RuntimeError("Seismic-information selection reached an invalid state")
            _, candidate, available, row = max(candidates, key=lambda item: item[0])
            selected.append(candidate)
            selected_rows.append(row)
        return tuple(sorted(selected))
    raise ValueError(selection_method)


def build_block_split(
    section_count: int,
    validation_start: int,
    validation_end: int,
    guard_sections: int,
    labeled_ratio: float,
    selection_seed: int,
    embeddings: np.ndarray | None = None,
    spatial_weight: float = 1.0,
    minimum_labeled_section_gap: int = 1,
    validation_blocks: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
    annotations: np.ndarray | None = None,
    selection_method: str = "seismic_information_non_adjacent",
) -> SplitManifest:
    blocks = (
        tuple((int(start), int(end)) for start, end in validation_blocks)
        if validation_blocks
        else ((int(validation_start), int(validation_end)),)
    )
    if not blocks or any(not 0 <= start <= end < section_count for start, end in blocks):
        raise ValueError("Invalid validation block")
    if len({index for start, end in blocks for index in range(start, end + 1)}) != sum(
        end - start + 1 for start, end in blocks
    ):
        raise ValueError("Validation blocks must not overlap")
    guard_sections = int(guard_sections)
    validation = {index for start, end in blocks for index in range(start, end + 1)}
    guard = set()
    for start, end in blocks:
        guard |= set(range(max(0, start - guard_sections), start))
        guard |= set(range(end + 1, min(section_count, end + guard_sections + 1)))
    guard -= validation
    train = sorted(set(range(section_count)) - validation - guard)
    labeled = select_labeled_sections(
        train,
        section_count,
        labeled_ratio,
        selection_seed,
        embeddings=embeddings,
        spatial_weight=spatial_weight,
        minimum_gap=minimum_labeled_section_gap,
        labels=annotations,
        selection_method=selection_method,
    )
    unlabeled = tuple(sorted(set(train) - set(labeled)))
    manifest = SplitManifest(
        section_count=int(section_count),
        train_indices=tuple(train),
        validation_indices=tuple(sorted(validation)),
        guard_indices=tuple(sorted(guard)),
        labeled_indices=labeled,
        unlabeled_indices=unlabeled,
        labeled_ratio=float(labeled_ratio),
        selection_seed=int(selection_seed),
        selection_method=selection_method,
        minimum_labeled_section_gap=int(minimum_labeled_section_gap),
        validation_blocks=tuple(blocks),
    )
    manifest.validate()
    return manifest


def save_split_manifest(path: str | Path, manifest: SplitManifest) -> None:
    atomic_json(path, manifest.as_dict())


def load_split_manifest(path: str | Path) -> SplitManifest:
    import json

    root = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest = SplitManifest(
        section_count=int(root["section_count"]),
        train_indices=tuple(int(x) for x in root["train_indices"]),
        validation_indices=tuple(int(x) for x in root["validation_indices"]),
        guard_indices=tuple(int(x) for x in root["guard_indices"]),
        labeled_indices=tuple(int(x) for x in root["labeled_indices"]),
        unlabeled_indices=tuple(int(x) for x in root["unlabeled_indices"]),
        labeled_ratio=float(root["labeled_ratio"]),
        selection_seed=int(root["selection_seed"]),
        selection_method=str(root.get("selection_method", "legacy_unknown")),
        minimum_labeled_section_gap=int(root.get("minimum_labeled_section_gap", 0)),
        validation_blocks=tuple(
            (int(block[0]), int(block[1])) for block in root.get("validation_blocks", [])
        ),
    )
    if not manifest.validation_blocks:
        manifest = SplitManifest(
            section_count=manifest.section_count,
            train_indices=manifest.train_indices,
            validation_indices=manifest.validation_indices,
            guard_indices=manifest.guard_indices,
            labeled_indices=manifest.labeled_indices,
            unlabeled_indices=manifest.unlabeled_indices,
            labeled_ratio=manifest.labeled_ratio,
            selection_seed=manifest.selection_seed,
            selection_method=manifest.selection_method,
            minimum_labeled_section_gap=manifest.minimum_labeled_section_gap,
            validation_blocks=(
                (min(manifest.validation_indices), max(manifest.validation_indices)),
            ),
        )
    manifest.validate()
    return manifest
