"""Paper-specific entry point. Run from the repository root."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
import numpy as np
from ssfs_semisup.preparation import prepare_split_artifacts
from ssfs_semisup.split import load_split_manifest
from ssfs_semisup.pretrain import pretrain_seed
from ssfs_semisup.trainer import train_seed
from ssfs_semisup.baselines import train as train_comparison
from ssfs_semisup.model import build_segmenter
from ssfs_semisup.ablation_evaluation import predict_section

SETTINGS = json.loads(Path(__file__).with_name("settings.json").read_text(encoding="ascii"))
MAIN = ("mpqc", "conss", "meanteacher")
EXAMPLES = (340, 168)


def setup(volume, work):
    """Only L and V labels are copied into the arrays accessible during training."""
    cfg = SETTINGS["mpqc"]
    split, few = cfg["split"], cfg["fewshot"]
    prepare_split_artifacts(
        volume / "full_seismic.npy",
        volume / "full_labels.npy",
        work / "split",
        cfg["data"]["shape"][0],
        *split["validation_block"],
        split["guard_sections"],
        few["active_ratio"],
        few["selection_seed"],
        minimum_labeled_section_gap=few["minimum_labeled_section_gap"],
        validation_blocks=[tuple(v) for v in split["validation_blocks"]],
        selection_method=few["selection_method"],
    )
    s = load_split_manifest(work / "split" / "split_manifest.json")
    if sorted(s.labeled_indices) != [0, 2, 391, 551, 600]:
        raise ValueError(
            "Unexpected labeled inlines. Verify data hashes and array orientation."
        )
    print(
        "L =",
        sorted(s.labeled_indices),
        "U =",
        len(s.unlabeled_indices),
        "V =",
        len(s.validation_indices),
        "G =",
        len(s.guard_indices),
    )


def configuration(volume, work, name, seed, device):
    root = deepcopy(SETTINGS[name])
    if seed not in root["experiment"]["seeds"]:
        raise ValueError("Seed not used for this method in the paper.")
    root["runtime"]["device"] = device
    folder = work / name
    paths = dict(
        development_seismic=volume / "full_seismic.npy",
        split_manifest=work / "split" / "split_manifest.json",
        sparse_labels=work / "split" / "sparse_labels.npy",
        validation_labels=work / "split" / "validation_labels.npy",
        output_root=folder / "outputs",
        checkpoint_root=folder / "checkpoints",
    )
    if root["self_supervised"]["enabled"]:
        shared = work / ("comparison" if name == "mpqc" else "ablation")
        paths["ssl_checkpoint"] = shared / "pretrain" / "seed-{seed}" / "checkpoint.pt"
    root["paths"] = {k: str(v) for k, v in paths.items()}
    return root


def fit(volume, work, name, seed, device):
    root = configuration(volume, work, name, seed, device)
    if name in ("conss", "meanteacher"):
        train_comparison(dict(root=root, seed=seed, method=name))
        return
    if root["self_supervised"]["enabled"]:
        # Each pretraining run is reused only in its original experiment group.
        ref = "mpqc" if name == "mpqc" else "R0"
        pre = configuration(volume, work, ref, seed, device)
        base = Path(pre["paths"]["ssl_checkpoint"]).parents[2]
        pre["paths"]["output_root"] = pre["paths"]["checkpoint_root"] = str(base)
        pretrain_seed(pre, seed)
    train_seed(root, seed)


def write_runs(file, field):
    """Store a 255 by 901 class image as ASCII class:length pairs, by row."""
    with file.open("w", encoding="ascii") as f:
        for row in field:
            edge = np.r_[0, np.where(row[1:] != row[:-1])[0] + 1, len(row)]
            print(" ".join(f"{row[i]}:{j-i}" for i, j in zip(edge[:-1], edge[1:])), file=f)


def refresh_counts(root, name, output):
    if name not in ("R0", "R2", "R6"):
        return
    folder = Path(root["paths"]["output_root"]) / "seed-17" / "diagnostic_snapshots"
    rows = []
    for e in [6, 16, 26, 36, 46] if name == "R0" else [46]:
        m = json.loads((folder / f"epoch-{e:04}.json").read_text())
        c2 = m["class_counts_after_quota"][2] if e == 16 else ""
        rows.append(f"{name},{e},{m['accepted_pixels']},{m['unlabeled_pixels']},{c2}")
    (output / f"refresh_{name}.csv").write_text("\n".join(rows) + "\n", encoding="ascii")


@torch.inference_mode()
def evaluate(volume, work, name, seed, device):
    """Freeze the V-selected network before accessing the U labels."""
    root = configuration(volume, work, name, seed, device)
    paths = root["paths"]
    checkpoint = Path(paths["checkpoint_root"]) / f"seed-{seed}" / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_segmenter(root["model"], 6)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    s = load_split_manifest(paths["split_manifest"])
    data = np.load(paths["development_seismic"], mmap_mode="r")
    truth = np.load(volume / "full_labels.npy", mmap_mode="r")
    dest = work / "counts"
    dest.mkdir(parents=True, exist_ok=True)
    for region, indices in (("U", s.unlabeled_indices), ("V", s.validation_indices)):
        if region == "V" and name == "pretrained_control":
            continue
        cm = np.zeros((6, 6), dtype=np.int64)
        for i in indices:
            pred = predict_section(
                model, data[i], state["normalization"], device, "window", 256, 128, 32
            ).argmax(0)
            actual = np.asarray(truth[i], dtype=np.int64)
            cm += np.bincount((6 * actual + pred).ravel(), minlength=36).reshape(6, 6)
            if name in MAIN and i in EXAMPLES and seed == 17:
                write_runs(dest / f"{name}_{i}.txt", pred.T)
        np.savetxt(
            dest / f"{name}_{seed}_{region}.csv",
            cm,
            fmt="%d",
            delimiter=",",
            header="C0,C1,C2,C3,C4,C5",
            comments="",
        )
    refresh_counts(root, name, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "train", "evaluate", "all"])
    p.add_argument("name", nargs="?", choices=SETTINGS)
    p.add_argument("seed", type=int, nargs="?")
    p.add_argument("--volume", type=Path, default=Path("volume"))
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    a = p.parse_args()
    volume, work = a.volume.resolve(), a.work.resolve()
    if a.action in ("prepare", "all"):
        setup(volume, work)
        if a.action == "prepare":
            return
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. CPU execution requires --device cpu.")
    if a.action == "all":
        jobs = [(n, s) for n, cfg in SETTINGS.items() for s in cfg["experiment"]["seeds"]]
        for operation in (fit, evaluate):
            for n, s in jobs:
                operation(volume, work, n, s, a.device)
    else:
        if not a.name or a.seed is None:
            p.error("Supply a method and a seed.")
        op = fit if a.action == "train" else evaluate
        op(volume, work, a.name, a.seed, a.device)


if __name__ == "__main__":
    main()
