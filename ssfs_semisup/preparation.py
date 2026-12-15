"""Save the partition and separate arrays for training and selection labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.format import open_memmap

from .io import atomic_json, sha256
from .split import (
    SplitManifest,
    build_block_split,
    compute_seismic_information_embeddings,
    save_split_manifest,
)


def _copy_selected_labels(
    source: np.ndarray,
    shape: tuple[int, int, int],
    indices: tuple[int, ...],
    output: Path,
) -> None:
    values = open_memmap(output, mode="w+", dtype=np.int8, shape=shape)
    values[:] = -1
    for index in indices:
        values[index] = np.asarray(source[index], dtype=np.int8)
    values.flush()


def prepare_split_artifacts(
    seismic_path: str | Path,
    annotation_path: str | Path,
    output_directory: str | Path,
    section_count: int,
    validation_start: int,
    validation_end: int,
    guard_sections: int,
    labeled_ratio: float,
    selection_seed: int,
    embeddings: np.ndarray | None = None,
    spatial_weight: float = 1.0,
    minimum_labeled_section_gap: int = 1,
    validation_blocks: list[tuple[int, int]] | None = None,
    selection_method: str = "seismic_information_non_adjacent",
) -> dict[str, Any]:
    seismic_path = Path(seismic_path).expanduser().resolve()
    annotation_path = Path(annotation_path).expanduser().resolve()
    output_directory = Path(output_directory).expanduser().resolve()
    seismic = np.load(seismic_path, mmap_mode="r")
    annotations = np.load(annotation_path, mmap_mode="r")
    if tuple(seismic.shape) != tuple(annotations.shape):
        raise ValueError("Seismic and annotation arrays have different shapes")
    if int(seismic.shape[0]) != int(section_count):
        raise ValueError("Configured section_count does not match seismic data")
    if selection_method == "seismic_information_non_adjacent" and embeddings is None:
        configured_blocks = (
            validation_blocks if validation_blocks else [(validation_start, validation_end)]
        )
        excluded = {
            index
            for start, end in configured_blocks
            for index in range(
                max(0, int(start) - int(guard_sections)),
                min(int(section_count), int(end) + int(guard_sections) + 1),
            )
        }
        candidate_indices = [
            index for index in range(int(section_count)) if index not in excluded
        ]
        embeddings = compute_seismic_information_embeddings(seismic, candidate_indices)
    manifest = build_block_split(
        section_count=section_count,
        validation_start=validation_start,
        validation_end=validation_end,
        guard_sections=guard_sections,
        labeled_ratio=labeled_ratio,
        selection_seed=selection_seed,
        embeddings=embeddings,
        spatial_weight=spatial_weight,
        minimum_labeled_section_gap=minimum_labeled_section_gap,
        validation_blocks=validation_blocks,
        annotations=annotations,
        selection_method=selection_method,
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    split_path = output_directory / "split_manifest.json"
    sparse_path = output_directory / "sparse_labels.npy"
    validation_path = output_directory / "validation_labels.npy"
    save_split_manifest(split_path, manifest)
    if selection_method == "seismic_information_non_adjacent" and embeddings is not None:
        ranking_path = output_directory / "seismic_information_ranking.json"
        atomic_json(
            ranking_path,
            {
                "selection_method": selection_method,
                "uses_human_labels": False,
                "candidate_indices": list(manifest.train_indices),
                "descriptors": np.asarray(embeddings, dtype=np.float32).tolist(),
                "selected_indices": list(manifest.labeled_indices),
            },
        )
    _copy_selected_labels(
        annotations, tuple(seismic.shape), manifest.labeled_indices, sparse_path
    )
    _copy_selected_labels(
        annotations, tuple(seismic.shape), manifest.validation_indices, validation_path
    )
    report = {
        "schema_version": 1,
        "seismic_path": str(seismic_path),
        "seismic_sha256": sha256(seismic_path),
        "annotation_source": str(annotation_path),
        "annotation_source_sha256": sha256(annotation_path),
        "annotation_source_used_only_for_preparation": True,
        "test_labels_opened": False,
        "split_manifest": str(split_path),
        "sparse_labels": str(sparse_path),
        "validation_labels": str(validation_path),
        "labeled_pixels": int((np.asarray(np.load(sparse_path, mmap_mode="r")) >= 0).sum()),
        "validation_sections": list(manifest.validation_indices),
        "labeled_sections": list(manifest.labeled_indices),
        "selection_method": manifest.selection_method,
        "minimum_labeled_section_gap": manifest.minimum_labeled_section_gap,
        "validation_blocks": [list(block) for block in manifest.validation_blocks],
        "selection_uses_human_labels": manifest.selection_method
        == "class_coverage_non_adjacent",
    }
    atomic_json(output_directory / "preparation_manifest.json", report)
    return report


def load_preparation_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
