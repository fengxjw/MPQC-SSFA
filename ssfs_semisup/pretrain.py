"""Masked amplitude reconstruction and transfer of all nonclassifier weights (equation 1)."""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .dataset import compute_train_statistics
from .io import atomic_json, sha256
from .model import build_segmenter, classification_prefixes, representation_state_dict
from .split import load_split_manifest
from .ablation_runtime import guard_config, capture_rng, restore_rng


class MaskedSectionDataset(Dataset):
    """Label-free random crops for masked seismic-amplitude reconstruction."""

    def __init__(
        self,
        seismic: np.ndarray | str | Path,
        indices: Iterable[int],
        statistics: dict[str, float],
        patch_size: tuple[int, int],
        samples_per_epoch: int,
        mask_fraction: float,
        mask_block: tuple[int, int],
        seed: int,
    ) -> None:
        self.seismic = (
            np.load(seismic, mmap_mode="r") if isinstance(seismic, (str, Path)) else seismic
        )
        self.indices = tuple(int(index) for index in indices)
        if not self.indices:
            raise ValueError("Masked pretraining requires at least one train section")
        self.mean = float(statistics["mean"])
        self.std = max(float(statistics["std"]), 1e-8)
        self.patch_size = tuple(int(value) for value in patch_size)
        self.samples_per_epoch = int(samples_per_epoch)
        self.mask_fraction = float(mask_fraction)
        self.mask_block = tuple(int(value) for value in mask_block)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, item: int):
        rng = np.random.default_rng(self.seed + self.epoch * self.samples_per_epoch + item)
        section_index = self.indices[int(rng.integers(0, len(self.indices)))]
        section = np.asarray(self.seismic[section_index], dtype=np.float32)
        patch_h, patch_w = self.patch_size
        top = int(rng.integers(0, max(1, section.shape[0] - patch_h + 1)))
        left = int(rng.integers(0, max(1, section.shape[1] - patch_w + 1)))
        target = np.zeros((patch_h, patch_w), dtype=np.float32)
        crop = section[top : top + patch_h, left : left + patch_w]
        target[: crop.shape[0], : crop.shape[1]] = (crop - self.mean) / self.std
        mask = np.zeros((patch_h, patch_w), dtype=bool)
        block_h, block_w = self.mask_block
        block_h, block_w = min(block_h, patch_h), min(block_w, patch_w)
        required = max(1, int(math.ceil(self.mask_fraction * patch_h * patch_w)))
        while int(mask.sum()) < required:
            y = int(rng.integers(0, patch_h - block_h + 1))
            x = int(rng.integers(0, patch_w - block_w + 1))
            mask[y : y + block_h, x : x + block_w] = True
        corrupted = target.copy()
        corrupted[mask] = 0.0
        return (
            torch.from_numpy(corrupted[None]),
            torch.from_numpy(target[None]),
            torch.from_numpy(mask[None]),
        )


def transfer_pretrained_backbone(
    model: torch.nn.Module, checkpoint: str | Path
) -> dict[str, Any]:
    checkpoint = Path(checkpoint).expanduser().resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source = payload.get("backbone_state")
    if not isinstance(source, dict):
        raise ValueError("SSL checkpoint does not contain backbone_state")
    expected_architecture = str(getattr(model, "ssfs_architecture", "upernet_resnet18"))
    checkpoint_architecture = str(payload.get("architecture", "upernet_resnet18"))
    if checkpoint_architecture != expected_architecture:
        raise ValueError(
            f"SSL checkpoint architecture {checkpoint_architecture} does not match "
            f"model architecture {expected_architecture}"
        )
    target = model.state_dict()
    prefixes = classification_prefixes(model)
    eligible = {name for name in target if not name.startswith(prefixes)}
    transferable = {
        name: value
        for name, value in source.items()
        if name in eligible and tuple(value.shape) == tuple(target[name].shape)
    }
    coverage = len(transferable) / max(len(eligible), 1)
    if coverage < 0.98:
        raise RuntimeError(f"SSL backbone transfer coverage {coverage:.3f} is insufficient")
    model.load_state_dict(transferable, strict=False)
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "coverage": coverage,
        "pretraining_uses_labels": False,
        "architecture": checkpoint_architecture,
        "train_indices": payload.get("train_indices"),
    }


def pretrain_seed(root: dict[str, Any], seed: int, force: bool = False) -> Path:
    config = root.get("self_supervised", {})
    run_dir = Path(root["paths"]["checkpoint_root"]) / "pretrain" / f"seed-{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved_config_path = run_dir / "resolved_config.json"
    guard_config(resolved_config_path, root)
    config_sha256 = sha256(resolved_config_path)
    final_path = run_dir / "checkpoint.pt"
    result_path = run_dir / "result.json"
    if final_path.is_file() and result_path.is_file() and not force:
        return final_path
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    deterministic = bool(root.get("experiment", {}).get("deterministic", True))
    runtime = root.get("runtime", {})
    torch.backends.cudnn.benchmark = bool(runtime.get("cudnn_benchmark", False))
    torch.backends.cudnn.deterministic = deterministic
    if torch.cuda.is_available():
        tf32 = bool(runtime.get("tf32", True))
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    split = load_split_manifest(root["paths"]["split_manifest"])
    seismic = np.load(root["paths"]["development_seismic"], mmap_mode="r")
    statistics = compute_train_statistics(
        seismic,
        split.train_indices,
        int(root["data"].get("normalization_sample_size", 200_000)),
        int(root["data"].get("normalization_seed", 20260804)),
    )
    patch = tuple(int(value) for value in config.get("patch_size", [128, 128]))
    block = tuple(int(value) for value in config.get("mask_block", [16, 16]))
    dataset = MaskedSectionDataset(
        seismic,
        split.train_indices,
        statistics,
        patch,
        int(config.get("samples_per_epoch", 4096)),
        float(config.get("mask_fraction", 0.4)),
        block,
        seed,
    )
    workers = int(config.get("num_workers", 0))
    loader = DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 16)),
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    requested = str(root.get("runtime", {}).get("device", "cuda"))
    device = torch.device(
        requested if requested != "cuda" or torch.cuda.is_available() else "cpu"
    )
    model = build_segmenter(root["model"], 1).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("learning_rate", 3e-4)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    epochs = int(config.get("epochs", 20))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(config.get("minimum_learning_rate", 1e-6))
    )
    resume_path = run_dir / "resume.pt"
    start_epoch = 0
    history: list[dict[str, float]] = []
    if resume_path.is_file() and not force:
        resume = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        start_epoch = int(resume["next_epoch"])
        history = list(resume["history"])
        if "rng_state" in resume:
            restore_rng(resume["rng_state"])
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        dataset.set_epoch(epoch)
        epoch_started = time.perf_counter()
        model.train()
        losses = []
        for corrupted, target, mask in loader:
            corrupted, target, mask = corrupted.to(device), target.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(corrupted)
            masked = F.smooth_l1_loss(prediction, target, reduction="none")
            loss = (masked * mask).sum() / mask.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config.get("gradient_clip", 1.0))
            )
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        record = {
            "epoch_seconds": time.perf_counter() - epoch_started,
            "epoch": float(epoch + 1),
            "masked_reconstruction_loss": float(np.mean(losses)),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        temporary = resume_path.with_suffix(".tmp")
        torch.save(
            {
                "rng_state": capture_rng(),
                "next_epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
            },
            temporary,
        )
        os.replace(temporary, resume_path)
        print(
            f"[ssl-s{seed}] epoch {epoch + 1}/{epochs} loss={record['masked_reconstruction_loss']:.6f}",
            flush=True,
        )
    payload = {
        "backbone_state": {
            name: value.cpu() for name, value in representation_state_dict(model).items()
        },
        "architecture": str(root["model"].get("architecture", "upernet_resnet18")),
        "normalization": statistics,
        "train_indices": list(split.train_indices),
        "validation_indices_used": [],
        "human_labels_used": False,
        "method": "masked_seismic_amplitude_reconstruction",
        "seed": int(seed),
        "config_sha256": config_sha256,
    }
    temporary = final_path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, final_path)
    atomic_json(
        result_path,
        {
            "status": "complete",
            "method": payload["method"],
            "human_labels_used": False,
            "target_unlabeled_amplitudes_used": True,
            "validation_amplitudes_used": False,
            "config_sha256": config_sha256,
            "train_indices": list(split.train_indices),
            "history": history,
            "runtime_seconds": time.perf_counter() - started,
        },
    )
    resume_path.unlink(missing_ok=True)
    return final_path
