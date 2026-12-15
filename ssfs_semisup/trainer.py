"""MPQC-SSFA training, V-based selection and periodic refresh (Figures 1-2)."""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import random
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .augmentations import augment_training_batch
from .calibration import fit_temperature_grid
from .dataset import (
    SemiSupervisedSectionDataset,
    ValidationSectionDataset,
    compute_train_statistics,
)
from .evaluation import confusion_matrix, metrics_from_confusion
from .io import atomic_json, sha256
from .model import (
    build_class_prototypes,
    build_segmenter,
    forward_logits_features,
    make_ema_teacher,
    update_ema_teacher,
)
from .objective import semi_supervised_loss
from .pseudo_bank import PseudoBank, generate_pseudo_bank
from .pretrain import transfer_pretrained_backbone
from .split import load_split_manifest
from .ablation_runtime import (
    guard_config,
    build_prototypes_if_needed,
    EpochSamples,
    save_pseudo_snapshot,
    runtime_environment,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_runtime(root: dict[str, Any]) -> None:
    runtime = root.get("runtime", {})
    deterministic = bool(root.get("experiment", {}).get("deterministic", True))
    torch.backends.cudnn.benchmark = bool(runtime.get("cudnn_benchmark", False))
    torch.backends.cudnn.deterministic = deterministic
    if torch.cuda.is_available():
        tf32 = bool(runtime.get("tf32", True))
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _prune_pseudo_generations(root: Path, retain: int, current: Path) -> list[str]:
    root = root.resolve()
    current = current.resolve()
    if current.parent != root:
        raise ValueError("Current pseudo bank is outside its configured generation root")
    generations = sorted(
        (path.resolve() for path in root.glob("generation-*") if path.is_dir()),
        key=lambda path: path.name,
    )
    removable = [path for path in generations[: -max(1, int(retain))] if path != current]
    removed = []
    for path in removable:
        if path.parent != root or not path.name.startswith("generation-"):
            raise ValueError(f"Refusing to prune unexpected pseudo path: {path}")
        shutil.rmtree(path)
        removed.append(str(path))
    return removed


def _torch_save_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _loader(
    dataset,
    batch_size: int,
    workers: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        generator=generator,
    )


def _build_datasets(
    root: dict[str, Any],
    statistics_: dict[str, float],
    pseudo_bank: PseudoBank | None,
):
    split = load_split_manifest(root["paths"]["split_manifest"])
    windowing = root.get("data", {}).get("windowing", {})
    window_size = windowing.get("size") if windowing.get("enabled", False) else None
    window_step = windowing.get("step") if windowing.get("enabled", False) else None
    pseudo_labels = pseudo_bank.labels if pseudo_bank else None
    pseudo_weights = pseudo_bank.weights if pseudo_bank else None
    train = SemiSupervisedSectionDataset(
        root["paths"]["development_seismic"],
        split.train_indices,
        root["paths"]["sparse_labels"],
        statistics_,
        output_multiple=int(root["model"].get("output_multiple", 8)),
        pseudo_labels=pseudo_labels,
        pseudo_weights=pseudo_weights,
        window_size=window_size,
        window_step=window_step,
    )
    labeled = SemiSupervisedSectionDataset(
        root["paths"]["development_seismic"],
        split.labeled_indices,
        root["paths"]["sparse_labels"],
        statistics_,
        output_multiple=int(root["model"].get("output_multiple", 8)),
        window_size=window_size,
        window_step=window_step,
    )
    validation = ValidationSectionDataset(
        root["paths"]["development_seismic"],
        root["paths"]["validation_labels"],
        split.validation_indices,
        statistics_,
        output_multiple=int(root["model"].get("output_multiple", 8)),
    )
    return split, train, labeled, validation


@torch.inference_mode()
def evaluate_validation(
    model,
    loader: DataLoader,
    device: torch.device,
    classes: int = 6,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    model.eval()
    matrix = np.zeros((classes, classes), dtype=np.int64)
    sampled_logits = []
    sampled_targets = []
    remaining = 200_000
    rng = np.random.default_rng(20260804)
    for inputs, targets, _, _ in loader:
        inputs = inputs.to(device)
        targets_device = targets.to(device)
        logits = model(inputs)
        predictions = logits.argmax(dim=1).cpu().numpy()
        target_numpy = targets.numpy()
        matrix += confusion_matrix(target_numpy, predictions, classes)
        valid = torch.nonzero(targets_device >= 0, as_tuple=False)
        if remaining > 0 and len(valid):
            take = min(remaining, len(valid))
            positions = rng.choice(len(valid), take, replace=False)
            chosen = valid[torch.as_tensor(positions, device=device)]
            sampled_logits.append(
                logits[chosen[:, 0], :, chosen[:, 1], chosen[:, 2]].detach().cpu()
            )
            sampled_targets.append(
                targets_device[chosen[:, 0], chosen[:, 1], chosen[:, 2]].detach().cpu()
            )
            remaining -= take
    if not sampled_logits:
        raise ValueError("Validation set contains no labels")
    values = torch.cat(sampled_logits).T[None, :, :, None]
    labels = torch.cat(sampled_targets)[None, :, None]
    return metrics_from_confusion(matrix), values, labels


@torch.inference_mode()
def collect_calibration_logits(
    model,
    loader: DataLoader,
    device: torch.device,
    maximum_pixels: int = 200_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect logits from either labeled-train or validation batches."""
    model.eval()
    sampled_logits: list[torch.Tensor] = []
    sampled_targets: list[torch.Tensor] = []
    remaining = int(maximum_pixels)
    generator = torch.Generator().manual_seed(20260804)
    for batch in loader:
        inputs, targets = batch[0].to(device), batch[1].to(device)
        logits = model(inputs)
        positions = torch.nonzero(targets >= 0, as_tuple=False)
        if remaining > 0 and len(positions):
            take = min(remaining, len(positions))
            order = torch.randperm(len(positions), generator=generator)[:take]
            chosen = positions[order.to(positions.device)]
            sampled_logits.append(
                logits[chosen[:, 0], :, chosen[:, 1], chosen[:, 2]].detach().cpu()
            )
            sampled_targets.append(
                targets[chosen[:, 0], chosen[:, 1], chosen[:, 2]].detach().cpu()
            )
            remaining -= take
        if remaining <= 0:
            break
    if not sampled_logits:
        raise ValueError("Temperature calibration source contains no labels")
    values = torch.cat(sampled_logits).T[None, :, :, None]
    labels = torch.cat(sampled_targets)[None, :, None]
    return values, labels


def _mean_metrics(records: list[dict[str, float]]) -> dict[str, float]:
    return {key: statistics.fmean(record[key] for record in records) for key in records[0]}


def _unlabeled_scale(epoch: int, warmup: int, ramp: int) -> float:
    if epoch < warmup:
        return 0.0
    return min(1.0, float(epoch - warmup + 1) / max(ramp, 1))


def train_seed(root: dict[str, Any], seed: int, force: bool = False) -> Path:
    paths = root["paths"]
    run_dir = Path(paths["checkpoint_root"]) / f"seed-{seed}"
    output_dir = Path(paths["output_root"]) / f"seed-{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_config_path = output_dir / "resolved_config.json"
    guard_config(resolved_config_path, root)
    config_sha256 = sha256(resolved_config_path)
    final_path = run_dir / "checkpoint.pt"
    result_path = output_dir / "result.json"
    if final_path.is_file() and result_path.is_file() and not force:
        return run_dir
    if force:
        for path in (run_dir / "resume.pt", final_path, result_path):
            path.unlink(missing_ok=True)
    _set_seed(seed)
    _configure_runtime(root)
    training = root["training"]
    runtime_device = str(root.get("runtime", {}).get("device", "cuda"))
    device = torch.device(
        runtime_device if runtime_device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    precision = str(training.get("precision", "fp32")).lower()
    if device.type == "cpu":
        precision = "fp32"
    elif device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seismic = np.load(paths["development_seismic"], mmap_mode="r")
    sparse_labels = np.load(paths["sparse_labels"], mmap_mode="r")
    split = load_split_manifest(paths["split_manifest"])
    statistics_path = output_dir / "normalization.json"
    if statistics_path.is_file():
        normalization = json.loads(statistics_path.read_text(encoding="utf-8"))
    else:
        normalization = compute_train_statistics(
            seismic,
            split.train_indices,
            sample_size=int(root["data"].get("normalization_sample_size", 200_000)),
            seed=int(root["data"].get("normalization_seed", 20260804)),
        )
        atomic_json(statistics_path, normalization)
    model_config = root["model"]
    student = build_segmenter(model_config, 6)
    ssl_transfer = None
    ssl_template = paths.get("ssl_checkpoint")
    if ssl_template and bool(root.get("self_supervised", {}).get("enabled", False)):
        ssl_path = Path(str(ssl_template).format(seed=seed))
        if not ssl_path.is_file():
            raise FileNotFoundError(f"Required pretraining checkpoint is missing: {ssl_path}")
        ssl_transfer = transfer_pretrained_backbone(student, ssl_path)
    student = student.to(device)
    teacher = make_ema_teacher(student).to(device)
    pseudo_bank: PseudoBank | None = None
    split, train_dataset, labeled_dataset, validation_dataset = _build_datasets(
        root, normalization, pseudo_bank
    )
    batch_size = int(training["batch_size"])
    workers = int(training.get("num_workers", 0))
    labeled_loader = _loader(labeled_dataset, batch_size, workers, True, seed + 1, device)
    validation_loader = _loader(validation_dataset, 1, workers, False, seed + 2, device)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    epochs = int(training["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=float(training["minimum_learning_rate"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")
    autocast_enabled = device.type == "cuda" and precision != "fp32"
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    start_epoch = 0
    global_step = 0
    history: list[dict[str, Any]] = []
    best_miou = -1.0
    best_epoch = 0
    stale_epochs = 0
    temperature = 1.0
    resume_path = run_dir / "resume.pt"
    resume = {}
    if resume_path.is_file() and not force:
        resume = torch.load(resume_path, map_location="cpu", weights_only=False)
        student.load_state_dict(resume["student"])
        teacher.load_state_dict(resume["teacher"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        if "scaler" in resume:
            scaler.load_state_dict(resume["scaler"])
        start_epoch = int(resume["next_epoch"])
        global_step = int(resume["global_step"])
        history = list(resume["history"])
        best_miou = float(resume["best_miou"])
        best_epoch = int(resume["best_epoch"])
        stale_epochs = int(resume["stale_epochs"])
        temperature = float(resume.get("temperature", 1.0))
        if "rng_state" in resume:
            _restore_rng_state(resume["rng_state"])
        if resume.get("pseudo_bank"):
            pseudo_bank = PseudoBank.from_directory(resume["pseudo_bank"])
            split, train_dataset, labeled_dataset, validation_dataset = _build_datasets(
                root, normalization, pseudo_bank
            )
            labeled_loader = _loader(
                labeled_dataset, batch_size, workers, True, seed + 1, device
            )
            validation_loader = _loader(validation_dataset, 1, workers, False, seed + 2, device)
    started = time.perf_counter()
    warmup = int(training["warmup_epochs"])
    refresh = int(training["pseudo_refresh_epochs"])
    pseudo_enabled = bool(root["pseudo_label"].get("enabled", True))
    ramp = int(training.get("unlabeled_ramp_epochs", 10))
    patience = int(training.get("early_stopping_patience", 8))
    prototypes = resume.get("prototypes")
    prototype_counts = resume.get("prototype_counts")
    if prototypes is not None:
        prototypes = prototypes.to(device)
    if prototype_counts is not None:
        prototype_counts = prototype_counts.to(device)
    for epoch in range(start_epoch, epochs):
        if stale_epochs >= patience:
            break
        epoch_started = time.perf_counter()
        refresh_seconds = 0.0
        should_refresh = (
            pseudo_enabled
            and epoch >= warmup
            and (
                pseudo_bank is None
                or (
                    not root["pseudo_label"].get("freeze_after_first", False)
                    and (epoch - warmup) % refresh == 0
                )
            )
        )
        if should_refresh:
            refresh_started = time.perf_counter()
            prototypes, prototype_counts = build_prototypes_if_needed(
                teacher, labeled_loader, 6, device, root
            )
            calibration_source = str(
                root["pseudo_label"].get("temperature_calibration_source", "labeled_train")
            )
            if calibration_source != "fixed":
                source_loader = (
                    labeled_loader
                    if calibration_source == "labeled_train"
                    else validation_loader
                )
                calibration_logits, calibration_targets = collect_calibration_logits(
                    teacher, source_loader, device
                )
                temperature, _ = fit_temperature_grid(
                    calibration_logits.to(device), calibration_targets.to(device)
                )
            else:
                temperature = float(root["pseudo_label"].get("fixed_temperature", 1.0))
            pseudo_loader = _loader(
                train_dataset, batch_size, workers, False, seed + 300 + epoch, device
            )
            pseudo_bank = generate_pseudo_bank(
                teacher=teacher,
                student=student,
                loader=pseudo_loader,
                sparse_labels=sparse_labels,
                shape=tuple(int(x) for x in seismic.shape),
                train_indices=split.train_indices,
                prototypes=prototypes,
                prototype_counts=prototype_counts,
                config=root["pseudo_label"],
                output_directory=output_dir / "pseudo" / f"generation-{epoch:04d}",
                epoch=epoch,
                total_epochs=epochs,
                device=device,
                temperature=temperature,
                previous_bank=pseudo_bank,
            )
            count = min(
                int(root.get("ablation", {}).get("snapshot_sections", 3)),
                len(split.unlabeled_indices),
            )
            if count:
                positions = np.linspace(0, len(split.unlabeled_indices) - 1, count, dtype=int)
                save_pseudo_snapshot(
                    pseudo_bank, [split.unlabeled_indices[i] for i in positions], epoch + 1
                )
            refresh_seconds = time.perf_counter() - refresh_started
            split, train_dataset, labeled_dataset, validation_dataset = _build_datasets(
                root, normalization, pseudo_bank
            )
            labeled_loader = _loader(
                labeled_dataset, batch_size, workers, True, seed + 1, device
            )
            validation_loader = _loader(validation_dataset, 1, workers, False, seed + 2, device)
        active_dataset = (
            labeled_dataset if epoch < warmup or not pseudo_enabled else train_dataset
        )
        if (
            epoch >= warmup
            and not pseudo_enabled
            and root.get("ablation", {}).get("budget") == "matched_steps"
        ):
            active_dataset = EpochSamples(
                labeled_dataset, len(train_dataset), seed + 20000 + epoch
            )
        train_loader = _loader(
            active_dataset, batch_size, workers, True, seed + 1000 + epoch, device
        )
        student.train()
        teacher.eval()
        batch_metrics: list[dict[str, float]] = []
        scale = _unlabeled_scale(epoch, warmup, ramp)
        for raw_batch in train_loader:
            raw_batch = tuple(value.to(device, non_blocking=True) for value in raw_batch)
            batch = augment_training_batch(raw_batch, training["augmentation"])
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast(
                device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled
            ):
                teacher_probability = torch.softmax(
                    teacher(batch["teacher_inputs"]).float() / temperature, dim=1
                )
            with torch.autocast(
                device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled
            ):
                student_logits, student_features = forward_logits_features(
                    student, batch["student_inputs"]
                )
                loss, metrics = semi_supervised_loss(
                    student_logits,
                    student_features,
                    teacher_probability,
                    batch["supervised"],
                    batch["supervised_weight"],
                    batch["pseudo"],
                    batch["pseudo_weight"],
                    root,
                    unlabeled_scale=scale,
                    prototypes=prototypes,
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {global_step}")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(
                student.parameters(), float(training["gradient_clip"])
            )
            if scaler.is_enabled():
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer_updated = scaler.get_scale() >= previous_scale
            else:
                optimizer.step()
                optimizer_updated = True
            if optimizer_updated:
                global_step += 1
                update_ema_teacher(
                    teacher=teacher,
                    student=student,
                    decay=float(training["teacher"]["ema_decay"]),
                    global_step=global_step,
                )
            batch_metrics.append(metrics)
        scheduler.step()
        validation_metrics, _, _ = evaluate_validation(teacher, validation_loader, device)
        mean_training = _mean_metrics(batch_metrics)
        current_miou = float(validation_metrics["pixel_miou"])
        improved = current_miou > best_miou + float(
            training.get("early_stopping_min_delta", 1e-4)
        )
        if improved:
            best_miou = current_miou
            best_epoch = epoch + 1
            stale_epochs = 0
            _torch_save_atomic(
                run_dir / "best.pt",
                {
                    "model": teacher.state_dict(),
                    "student": student.state_dict(),
                    "teacher": teacher.state_dict(),
                    "epoch": epoch + 1,
                    "normalization": normalization,
                    "validation": validation_metrics,
                    "temperature": temperature,
                    "split_sha256": sha256(paths["split_manifest"]),
                    "config_sha256": config_sha256,
                },
            )
        else:
            stale_epochs += 1
        record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "epoch_seconds": time.perf_counter() - epoch_started,
            "refresh_seconds": refresh_seconds,
            "sample_exposures": len(active_dataset),
            "supervised_pixel_exposures": sum(m["supervised_pixels"] for m in batch_metrics),
            "pseudo_pixel_exposures": sum(m["pseudo_pixels"] for m in batch_metrics),
            "unlabeled_scale": scale,
            "temperature": temperature,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "training": mean_training,
            "validation": validation_metrics,
            "pseudo_bank": str(pseudo_bank.directory) if pseudo_bank else None,
            "pseudo_summary": (
                {
                    key: value
                    for key, value in json.loads(
                        pseudo_bank.manifest.read_text(encoding="utf-8")
                    ).items()
                    if key
                    in {
                        "coverage_U",
                        "unlabeled_pixels",
                        "class_counts_before_quota",
                        "retained_pixels",
                        "added_pixels_after_all_controls",
                        "revoked_pixels",
                        "generation_epoch",
                        "global_threshold",
                        "class_thresholds",
                        "accepted_pixels",
                        "coverage",
                        "class_counts_after_quota",
                        "new_pixels_before_cap",
                        "new_pixels_after_cap",
                        "reject_reason_counts",
                    }
                }
                if pseudo_bank is not None
                else None
            ),
        }
        history.append(record)
        print(
            f"[mpqc-s{seed}] epoch {epoch + 1}/{epochs} "
            f"loss={mean_training['total']:.6f} val_mIoU={current_miou:.6f}",
            flush=True,
        )
        resume = {
            "prototypes": prototypes.detach().cpu() if prototypes is not None else None,
            "prototype_counts": (
                prototype_counts.detach().cpu() if prototype_counts is not None else None
            ),
            "next_epoch": epoch + 1,
            "global_step": global_step,
            "student": student.state_dict(),
            "teacher": teacher.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "rng_state": _rng_state(),
            "history": history,
            "best_miou": best_miou,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "temperature": temperature,
            "pseudo_bank": str(pseudo_bank.directory) if pseudo_bank else None,
        }
        _torch_save_atomic(resume_path, resume)
        if pseudo_bank is not None:
            removed_banks = _prune_pseudo_generations(
                output_dir / "pseudo",
                int(root["pseudo_label"].get("retain_generations", 2)),
                pseudo_bank.directory,
            )
            if removed_banks:
                record["pruned_pseudo_banks"] = removed_banks
        if stale_epochs >= patience:
            break
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    teacher.load_state_dict(best["model"])
    final_validation, _, _ = evaluate_validation(teacher, validation_loader, device)
    _torch_save_atomic(
        final_path,
        {
            "model": teacher.state_dict(),
            "student": best["student"],
            "teacher": teacher.state_dict(),
            "classes": 6,
            "seed": seed,
            "normalization": normalization,
            "temperature": float(best.get("temperature", temperature)),
            "best_epoch": best_epoch,
            "split_sha256": sha256(paths["split_manifest"]),
            "config_sha256": config_sha256,
            "ssl_transfer": ssl_transfer,
            "architecture": str(model_config.get("architecture", "upernet_resnet18")),
        },
    )
    result = {
        "protocol": root["experiment"]["id"],
        "seed": seed,
        "status": "development_complete",
        "best_epoch": best_epoch,
        "best_validation_miou": best_miou,
        "final_validation": final_validation,
        "history": history,
        "global_step": global_step,
        "epoch_runtime_seconds": sum(r.get("epoch_seconds", 0) for r in history),
        "environment": runtime_environment(),
        "ablation": root.get("ablation", {}),
        "normalization": normalization,
        "ssl_transfer": ssl_transfer,
        "architecture": str(model_config.get("architecture", "upernet_resnet18")),
        "labeled_sections": list(split.labeled_indices),
        "unlabeled_sections": len(split.unlabeled_indices),
        "validation_sections": list(split.validation_indices),
        "guard_sections": list(split.guard_indices),
        "test_paths_configured": False,
        "config_sha256": config_sha256,
        "runtime_seconds": time.perf_counter() - started,
        "peak_cuda_memory_mib": (
            float(torch.cuda.max_memory_allocated(device) / (1024**2))
            if device.type == "cuda"
            else None
        ),
    }
    atomic_json(result_path, result)
    resume_path.unlink(missing_ok=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return run_dir
