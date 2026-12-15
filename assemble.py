"""Reassemble the benchmark blocks in inline, crossline and time order."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap


from ssfs_semisup.io import atomic_json, sha256


SHAPES = {
    "train": (401, 701, 255),
    "test1": (200, 701, 255),
    "test2": (601, 200, 255),
}


def _paths(source_root: Path) -> dict[str, dict[str, Path]]:
    return {
        "train": {
            "seismic": source_root / "train" / "train_seismic.npy",
            "labels": source_root / "train" / "train_labels.npy",
        },
        "test1": {
            "seismic": source_root / "test_once" / "test1_seismic.npy",
            "labels": source_root / "test_once" / "test1_labels.npy",
        },
        "test2": {
            "seismic": source_root / "test_once" / "test2_seismic.npy",
            "labels": source_root / "test_once" / "test2_labels.npy",
        },
    }


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.corrcoef(np.asarray(left).reshape(-1), np.asarray(right).reshape(-1))[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble the audited F3 601x901x255 volume")
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source_root = Path(args.source_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    sources = _paths(source_root)
    manifest_path = output_root / "assembly_manifest.json"
    seismic_path = output_root / "full_seismic.npy"
    labels_path = output_root / "full_labels.npy"
    if (
        manifest_path.is_file()
        and seismic_path.is_file()
        and labels_path.is_file()
        and not args.force
    ):
        print(f"reuse assembled volume: {output_root}")
        return
    for block, expected in SHAPES.items():
        for kind, path in sources[block].items():
            if not path.is_file():
                raise FileNotFoundError(path)
            actual = tuple(np.load(path, mmap_mode="r").shape)
            if actual != expected:
                raise ValueError(f"{block} {kind}: expected {expected}, got {actual}")

    output_root.mkdir(parents=True, exist_ok=True)
    arrays = {
        block: {kind: np.load(path, mmap_mode="r") for kind, path in block_paths.items()}
        for block, block_paths in sources.items()
    }
    seismic = open_memmap(
        seismic_path, mode="w+", dtype=arrays["train"]["seismic"].dtype, shape=(601, 901, 255)
    )
    labels = open_memmap(labels_path, mode="w+", dtype=np.int8, shape=(601, 901, 255))
    seismic[0:200, 0:701] = arrays["test1"]["seismic"]
    seismic[200:601, 0:701] = arrays["train"]["seismic"]
    seismic[0:601, 701:901] = arrays["test2"]["seismic"]
    labels[0:200, 0:701] = arrays["test1"]["labels"]
    labels[200:601, 0:701] = arrays["train"]["labels"]
    labels[0:601, 701:901] = arrays["test2"]["labels"]
    seismic.flush()
    labels.flush()

    seam = {
        "test1_to_train_inline_corr": _correlation(seismic[199, 0:701], seismic[200, 0:701]),
        "core_to_test2_crossline_corr": _correlation(seismic[:, 700], seismic[:, 701]),
    }
    records = {
        block: {
            kind: {"path": str(path), "shape": list(SHAPES[block]), "sha256": sha256(path)}
            for kind, path in block_paths.items()
        }
        for block, block_paths in sources.items()
    }
    atomic_json(
        manifest_path,
        {
            "schema_version": 1,
            "status": "full_volume_assembled",
            "shape": [601, 901, 255],
            "placements": {
                "test1": "full[0:200,0:701,:]",
                "train": "full[200:601,0:701,:]",
                "test2": "full[0:601,701:901,:]",
            },
            "seismic_only_seam_audit": seam,
            "sources": records,
            "outputs": {
                "seismic": {"path": str(seismic_path), "sha256": sha256(seismic_path)},
                "labels": {"path": str(labels_path), "sha256": sha256(labels_path)},
            },
        },
    )
    print(json.dumps({"output": str(output_root), "seam": seam}, indent=2))


if __name__ == "__main__":
    main()
