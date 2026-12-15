"""CONSS mechanism adaptation and plain CE/MSE/EMA Mean Teacher."""

import copy
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from ssfs_semisup.model import build_segmenter, make_ema_teacher, update_ema_teacher
from ssfs_semisup.dataset import SemiSupervisedSectionDataset, compute_train_statistics
from ssfs_semisup.split import load_split_manifest
from ssfs_semisup.ablation_runtime import guard_config, capture_rng, restore_rng, EpochSamples
from ssfs_semisup.ablation_evaluation import predict_section
from ssfs_semisup.evaluation import confusion_matrix, metrics_from_confusion
from ssfs_semisup.io import atomic_json
from .losses import (
    supervised_loss,
    soft_consistency,
    aligned_geometry,
    strong_view,
    conss_contrast,
)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def valid_pixels(batch, depth, device):
    h, w = batch[0].shape[-2:]
    return (
        torch.arange(h, device=device)[None, :, None] < batch[7].to(device)[:, None, None]
    ) & (torch.arange(w, device=device)[None, None, :] < depth)


def mean_teacher_loss(logits, probability, targets, valid, weight):
    sup = supervised_loss(logits, targets)
    consistency = soft_consistency(logits, probability, valid)
    return sup + weight * consistency, {
        "supervised": float(sup.detach()),
        "consistency": float(consistency.detach()),
        "consistency_weight": float(weight),
    }


def step_loss(method, model, teacher, projection, lb, ub, root, depth, device, epoch, fraction):
    cfg = root["comparison"]
    if method == "meanteacher":
        x = torch.cat((lb[0], ub[0])).to(device)
        # U targets explicitly discarded even if a caller supplies unexpected labels.
        y = torch.cat((lb[1], torch.full_like(ub[1], -1))).to(device)
        valid = torch.cat((valid_pixels(lb, depth, device), valid_pixels(ub, depth, device)))
        x, y, valid = aligned_geometry(
            x, y, valid, {"lateral_shift_max": 0, "lateral_flip_probability": 0.5}
        )
        mt = cfg["meanteacher"]
        noise = mt["noise_std"]
        teacher.eval()
        with torch.no_grad():
            probability = teacher(x + torch.randn_like(x) * noise).float().softmax(1)
        logits = model(x + torch.randn_like(x) * noise)
        progress = min(1.0, (epoch + fraction) / max(1, mt["ramp_epochs"]))
        weight = mt["consistency_weight"] * math.exp(-5 * (1 - progress) ** 2)
        return mean_teacher_loss(logits, probability, y, valid, weight)
    if method != "conss":
        raise ValueError(method)
    aug = {
        "lateral_flip_probability": 0.5,
        "lateral_shift_max": 8,
        "amplitude_scale_range": [0.9, 1.1],
        "strong_noise_std": 0.03,
        "local_mask_fraction": 0.05,
    }
    x, y = lb[0].to(device), lb[1].to(device)
    vl = valid_pixels(lb, depth, device)
    x, y, vl = aligned_geometry(x, y, vl, aug)
    logits, features = model.forward_with_features(strong_view(x, aug))
    sup = supervised_loss(logits, y, cfg["conss"]["label_smoothing"])
    contrast = logits.sum() * 0
    active = 0
    if ub is not None:
        u = ub[0].to(device)
        uy = torch.full_like(ub[1].to(device), -1)
        vu = valid_pixels(ub, depth, device)
        u, uy, vu = aligned_geometry(u, uy, vu, aug)
        lu, fu = model.forward_with_features(strong_view(u, aug))
        projected = projection(torch.cat((features, fu)))
        contrast, active = conss_contrast(
            projected,
            torch.cat((logits, lu)).float().softmax(1),
            torch.cat((y, uy)),
            torch.cat((vl, vu)),
            cfg["conss"],
        )
    return sup + contrast, {
        "supervised": float(sup.detach()),
        "contrastive": float(contrast.detach()),
        "active_classes": active,
    }


@torch.inference_mode()
def validate(model, seismic, labels, split, norm, root, device):
    model.eval()
    cm = np.zeros((6, 6), np.int64)
    for i in split.validation_indices:
        p = predict_section(
            model,
            seismic[i],
            norm,
            device,
            "whole",
            root["data"]["windowing"]["size"],
            root["data"]["windowing"]["step"],
            root["model"]["output_multiple"],
        )
        cm += confusion_matrix(labels[i], p.argmax(0), 6)
    return metrics_from_confusion(cm)


def train(job):
    root = job["root"]
    seed = job["seed"]
    method = job["method"]
    device = torch.device(root["runtime"]["device"])
    out = Path(root["paths"]["output_root"]) / f"seed-{seed}"
    ck = Path(root["paths"]["checkpoint_root"]) / f"seed-{seed}"
    ck.mkdir(parents=True, exist_ok=True)
    guard_config(out / "resolved_config.json", root)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(root["experiment"]["deterministic"], warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = root["runtime"].get("tf32", True)
    torch.backends.cudnn.allow_tf32 = root["runtime"].get("tf32", True)
    split = load_split_manifest(root["paths"]["split_manifest"])
    seismic = np.load(root["paths"]["development_seismic"], mmap_mode="r")
    norm = compute_train_statistics(
        seismic,
        split.train_indices,
        root["data"]["normalization_sample_size"],
        root["data"]["normalization_seed"],
    )
    validation = np.load(root["paths"]["validation_labels"], mmap_mode="r")
    model = build_segmenter(root["model"], 6).to(device)
    teacher = make_ema_teacher(model) if method == "meanteacher" else None
    projection = (
        nn.Sequential(nn.Conv2d(96, 128, 1), nn.ReLU(), nn.Conv2d(128, 128, 1)).to(device)
        if method == "conss"
        else None
    )
    parameters = list(model.parameters()) + (
        list(projection.parameters()) if projection is not None else []
    )
    cfg = root["training"]
    optimizer = torch.optim.AdamW(
        parameters, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=cfg["minimum_learning_rate"]
    )
    mixed = device.type == "cuda" and cfg["precision"] != "fp32"
    dtype = torch.bfloat16 if cfg["precision"] == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=mixed and cfg["precision"] == "fp16")
    datasets = {}
    for name, indices in [
        ("L", split.labeled_indices),
        ("U", split.unlabeled_indices),
        ("D", split.train_indices),
    ]:
        datasets[name] = SemiSupervisedSectionDataset(
            seismic,
            indices,
            root["paths"]["sparse_labels"],
            norm,
            output_multiple=root["model"]["output_multiple"],
            window_size=root["data"]["windowing"]["size"],
            window_step=root["data"]["windowing"]["step"],
        )
    start = step = attempts = 0
    best = -1.0
    history = []
    resume = ck / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if teacher is not None and state.get("ema_update_version") != "teacher-from-student-v2":
            raise ValueError(
                "Old Mean Teacher resume is invalid: restart in a new work directory."
            )
        model.load_state_dict(state["model"])
        if teacher is not None:
            teacher.load_state_dict(state["teacher"])
        if projection is not None:
            projection.load_state_dict(state["projection"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, step, attempts, best, history = (
            state["next_epoch"],
            state["step"],
            state["attempts"],
            state["best"],
            state["history"],
        )
        restore_rng(state["rng"])
    for epoch in range(start, cfg["epochs"]):
        now = time.perf_counter()
        is_warmup = epoch < cfg["warmup_epochs"]
        count = len(datasets["L"]) if is_warmup else len(datasets["D"])
        loaders = {}
        for offset, key in enumerate(["L", "U"]):
            if key == "U" and method == "conss" and is_warmup:
                continue
            s = seed + 1000 * epoch + offset
            loaders[key] = DataLoader(
                EpochSamples(datasets[key], count, s),
                batch_size=cfg["batch_size"],
                num_workers=cfg["num_workers"],
                generator=torch.Generator().manual_seed(s),
                pin_memory=device.type == "cuda",
                persistent_workers=False,
            )
        ui = iter(loaders["U"]) if "U" in loaders else None
        model.train()
        if projection is not None:
            projection.train()
        sums = {}
        n = 0
        for k, lb in enumerate(loaders["L"]):
            ub = next(ui) if ui is not None else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=dtype, enabled=mixed):
                loss, parts = step_loss(
                    method,
                    model,
                    teacher,
                    projection,
                    lb,
                    ub,
                    root,
                    seismic.shape[2],
                    device,
                    epoch,
                    k / len(loaders["L"]),
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{method} epoch {epoch+1}: non-finite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, cfg["gradient_clip"])
            previous = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            attempts += 1
            if scaler.get_scale() >= previous:
                step += 1
                if teacher is not None:
                    update_ema_teacher(
                        teacher=teacher,
                        student=model,
                        decay=root["comparison"]["meanteacher"]["ema_decay"],
                        global_step=step,
                    )
            parts["total"] = float(loss.detach())
            n += 1
            for key, value in parts.items():
                sums[key] = sums.get(key, 0.0) + value
        selected = teacher if teacher is not None else model
        val = validate(selected, seismic, validation, split, norm, root, device)
        scheduler.step()
        row = {
            "epoch": epoch + 1,
            "losses": {k: v / n for k, v in sums.items()},
            "validation": val,
            "optimizer_steps": step,
            "update_attempts": attempts,
            "seconds": time.perf_counter() - now,
            "L_samples": count,
            "U_samples": count if ui is not None else 0,
        }
        history.append(row)
        if val["pixel_miou"] > best + cfg["early_stopping_min_delta"]:
            best = val["pixel_miou"]
            save(
                ck / "best.pt",
                {
                    "model": selected.state_dict(),
                    "normalization": norm,
                    "epoch": epoch + 1,
                    "seed": seed,
                    "method": method,
                    "selected_by": "whole_inline_V",
                    "selection_model": "EMA_teacher" if teacher is not None else "student",
                    "validation": val,
                    "projection": projection.state_dict() if projection is not None else None,
                },
            )
        save(
            resume,
            {
                "model": model.state_dict(),
                "teacher": teacher.state_dict() if teacher is not None else None,
                "ema_update_version": (
                    "teacher-from-student-v2" if teacher is not None else None
                ),
                "projection": projection.state_dict() if projection is not None else None,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": capture_rng(),
                "next_epoch": epoch + 1,
                "step": step,
                "attempts": attempts,
                "best": best,
                "history": history,
            },
        )
        atomic_json(out / "history.json", history)
        print(
            f'[{method} seed {seed}] epoch {epoch+1}/{cfg["epochs"]}, loss={sums["total"]/n:.5f}, V mIoU={val["pixel_miou"]:.6f}',
            flush=True,
        )
        del loaders, ui
    best_state = torch.load(ck / "best.pt", map_location="cpu", weights_only=False)
    save(ck / "checkpoint.pt", best_state)
    atomic_json(
        out / "result.json",
        {
            "method": method,
            "seed": seed,
            "history": history,
            "best_epoch": best_state["epoch"],
            "optimizer_steps": step,
            "update_attempts": attempts,
            "pretraining": False,
            "peak_cuda_memory_mib": (
                torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
            ),
        },
    )
