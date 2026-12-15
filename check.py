"""Offline verification for the archived results and the model interface.

    python check.py                 # NumPy, no external files or GPU
    python check.py --model         # also exercise the PyTorch pipeline on CPU
    python check.py --volume volume # verify the assembled arrays and Fig. 6
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"


def require(condition, description):
    if not condition:
        raise ValueError(description)


def check_study():
    from report import split_groups, tables, read_image, METHODS
    import numpy as np

    groups = split_groups(None)
    require([len(groups[k]) for k in "LUVG"] == [5, 488, 60, 48], "Table 1")
    require(340 in groups["U"] and 168 in groups["U"], "Figure 6 indices")
    require(len(list(EVIDENCE.glob("*_[UV].csv"))) == 35, "Missing confusion counts")
    for method in METHODS:
        for inline in (340, 168):
            a = read_image(EVIDENCE / f"{method}_{inline}.txt")
            require(a.shape == (255, 901) and np.all((0 <= a) & (a < 6)), "Class map")
    with TemporaryDirectory() as folder:
        dest = Path(folder)
        tables(EVIDENCE, dest, groups)
        for index in range(1, 6):
            name = f"Table{index}.csv"
            def read(path):
                with path.open(encoding="ascii", newline="") as handle:
                    return list(csv.reader(handle))
            require(read(dest / name) == read(ROOT / "examples" / "expected" / name),
                    f"{name} differs from the reference table")
    print("PASS: Tables 1-5, 35 count matrices and six section maps.")


def check_volume(folder):
    import numpy as np
    from report import read_image, metrics
    sums = {
        "full_labels.npy": "b5ed23f6399cfce125b7213f963fa90eb7995ccfc7589cda7e43eea03d33fc97",
        "full_seismic.npy": "9a242882565d7d7ff4bab14317d7ddb558b46036d30978a1f1973159fb7018a1",
    }
    for name, digest in sums.items():
        h = hashlib.sha256()
        with (folder / name).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(block)
        require(h.hexdigest() == digest, f"Check file version or array orientation: {name}")
    y = np.load(folder / "full_labels.npy", mmap_mode="r")
    for i, scores in [(340, [88.16, 59.31, 74.12]), (168, [81.65, 71.72, 70.99])]:
        truth = y[i].T.astype("int64")
        for j, name in enumerate(["mpqc", "conss", "meanteacher"]):
            field = read_image(EVIDENCE / f"{name}_{i}.txt")
            cm = np.bincount((6 * truth + field).ravel(), minlength=36).reshape(6, 6)
            require(round(float(metrics(cm)[0]), 2) == scores[j], f"Figure 6: {name}, {i}")
            if i == 340:
                region = np.s_[185:255, 430:580]
                recall = (field[region][truth[region] == 5] == 5).mean()
                require(round(100 * float(recall), 2) == [75.12, 9.56, 13.89][j],
                        f"Figure 6, box B: {name}")
    print("PASS: Both volume hashes, six section scores and three C5 recalls.")


def check_model():
    """Check interfaces with a deterministic dummy tensor, never used as evidence."""
    import torch
    from ssfs_semisup.model import build_segmenter, make_ema_teacher, update_ema_teacher
    from ssfs_semisup.objective import semi_supervised_loss
    from ssfs_semisup.augmentations import make_tta_view, invert_tta
    from ssfs_semisup.pseudo_bank import scheduled_threshold

    torch.manual_seed(17)
    torch.set_num_threads(2)
    cfg = json.loads((ROOT / "settings.json").read_text())["mpqc"]
    x = torch.linspace(-1, 1, 128 * 128).view(1, 1, 128, 128)
    with torch.no_grad():
        reconstruction = build_segmenter(cfg["model"], 1).eval()(x)
        require(reconstruction.shape == x.shape, "Reconstruction shape")
        for v in range(6):
            view, flip, factor = make_tta_view(x, v)
            require(torch.allclose(invert_tta(view, flip) / factor, x), "View alignment")
        s = scheduled_threshold(cfg["pseudo_label"], 5, 50)
        require(abs(s - (0.95 - 0.10 * 5 / 49)) < 1e-7, "Confidence schedule")
    model = build_segmenter(cfg["model"], 6)
    teacher = make_ema_teacher(model).eval()
    batch = torch.cat([x, x.flip(-2)])
    with torch.no_grad():
        prob = teacher(batch).softmax(1)
    logits, features = model.forward_with_features(batch)
    require(tuple(logits.shape) == (2, 6, 128, 128), "Segmentation shape")
    require(features.shape[1] == 96, "Feature depth")
    labels = torch.arange(128 * 128).view(128, 128) % 6
    missing = torch.full_like(labels, -1)
    human = torch.stack([labels, missing])
    pseudo = torch.stack([missing, prob[1].argmax(0)])
    weights = (pseudo >= 0).float() * prob.max(1).values
    loss, parts = semi_supervised_loss(
        logits, features, prob, human, (human >= 0).float(), pseudo, weights,
        cfg, 1.0, torch.randn(6, 96))
    require(torch.isfinite(loss).item(), "Objective must be finite")
    loss.backward()
    require(torch.isfinite(model.classifier.weight.grad).all().item(), "Gradients")
    update_ema_teacher(teacher, model, cfg["training"]["teacher"]["ema_decay"], 1)
    print("PASS: Reconstruction, alignment, segmentation, loss, backward and EMA.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", action="store_true", help="Run an offline CPU interface test.")
    p.add_argument("--volume", type=Path, help="Check the original full-volume files.")
    args = p.parse_args()
    if args.model:
        check_model()
    check_study()
    if args.volume is not None:
        check_volume(args.volume)


if __name__ == "__main__":
    main()
