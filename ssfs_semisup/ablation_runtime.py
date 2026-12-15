"""Shared experiment contracts. No held-out annotation access in this module."""

from pathlib import Path
import copy, hashlib, json, os, random
import numpy as np
import torch
from .io import atomic_json

VERSION = "MPQC-SSFA"


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=True, default=str).encode()
    ).hexdigest()


def guard_config(path, root):
    path = Path(path)
    clean = {k: v for k, v in root.items() if k != "_config_path"}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if digest(old) != digest(clean):
            raise ValueError(
                f"Configuration changed in existing run: {path}. Use a new work directory."
            )
    else:
        atomic_json(path, clean)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def build_prototypes_if_needed(model, loader, classes, device, root):
    p = root["pseudo_label"]
    if not (
        p.get("prototype_gate", True)
        or p.get("prototype_weight", True)
        or root["training"]["loss_weights"]["prototype"] > 0
    ):
        return None, None
    from .model import build_class_prototypes

    return build_class_prototypes(model, loader, classes, device)


def apply_training_weights(target, weight, root):
    mode = root.get("ablation", {}).get("training_weight_mode", "quality")
    if mode == "uniform":
        return ((target >= 0) & (weight > 0)).to(weight.dtype)
    if mode != "quality":
        raise ValueError(mode)
    return weight


class EpochSamples(torch.utils.data.Dataset):
    """Deterministic shuffled passes over L, matching the number of D samples.

    Whole passes plus a partial pass; no labels or sample weights are altered.
    """

    def __init__(self, base, count, seed):
        self.base = base
        rng = np.random.default_rng(seed)
        self.positions = np.concatenate(
            [rng.permutation(len(base)) for _ in range((count + len(base) - 1) // len(base))]
        )[:count]

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        return self.base[int(self.positions[i])]


def runtime_environment():
    import platform, psutil, torchvision

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_memory_bytes": (
            torch.cuda.get_device_properties(0).total_memory
            if torch.cuda.is_available()
            else None
        ),
        "cpu_count": os.cpu_count(),
        "ram_bytes": psutil.virtual_memory().total,
        "threads": torch.get_num_threads(),
    }


def save_pseudo_snapshot(bank, indices, epoch):
    """Fixed amplitude-only selected sections, no human truth read here."""
    fields = {
        "labels": bank.labels,
        "weights": bank.weights,
        "accepted": bank.accepted,
        "confidence": bank.confidence,
        "entropy": bank.entropy,
        "variance": bank.variance,
        "agreement": bank.agreement,
        "prototype": bank.prototype_similarity,
        "reject": bank.reject_reason,
    }
    values = {"indices": np.asarray(indices, dtype=np.int32), "epoch": np.asarray(epoch)}
    for key, path in fields.items():
        a = np.load(path, mmap_mode="r")
        values[key] = np.array(a[list(indices)])
        del a
    out = bank.directory.parent.parent / "diagnostic_snapshots"
    out.mkdir(exist_ok=True)
    final = out / f"epoch-{epoch:04d}.npz"
    temp = final.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **values)
    os.replace(temp, final)
    manifest = json.loads(bank.manifest.read_text(encoding="utf-8"))
    atomic_json(out / f"epoch-{epoch:04d}.json", manifest)


def transition_statistics(arrays, indices, sparse_labels, previous_bank):
    before = np.load(previous_bank.accepted, mmap_mode="r") if previous_bank else None
    n = old = retained = added = revoked = 0
    for i in indices:
        valid = np.asarray(sparse_labels[i]) < 0
        now = (np.asarray(arrays["accepted"][i]) > 0) & valid
        prev = (np.asarray(before[i]) > 0) & valid if before is not None else np.zeros_like(now)
        n += int(valid.sum())
        old += int(prev.sum())
        retained += int((now & prev).sum())
        added += int((now & ~prev).sum())
        revoked += int((~now & prev).sum())
    return {
        "unlabeled_pixels": n,
        "coverage_U": (retained + added) / max(n, 1),
        "previous_accepted_pixels": old,
        "retained_pixels": retained,
        "added_pixels_after_all_controls": added,
        "revoked_pixels": revoked,
    }
