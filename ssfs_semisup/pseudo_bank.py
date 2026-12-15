"""Generate and rank pseudo-labels. Apply the new-pixel cap before class suppression."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from numpy.lib.format import open_memmap
from torch.nn import functional as F

from .augmentations import invert_tta, make_tta_view
from .io import atomic_json, state_dict_sha256
from .model import forward_logits_features
from .ablation_runtime import transition_statistics


LOW_CONFIDENCE = 1
HIGH_ENTROPY = 2
LOW_VIEW_AGREEMENT = 4
HIGH_VIEW_VARIANCE = 8
TEACHER_STUDENT_DISAGREEMENT = 16
PROTOTYPE_MISMATCH = 32
CLASS_QUOTA = 64
HUMAN_LABEL = 128
NON_TRAIN_SECTION = 256
NEW_PIXEL_CAP = 512

REJECT_REASON_NAMES = {
    LOW_CONFIDENCE: "low_confidence",
    HIGH_ENTROPY: "high_entropy",
    LOW_VIEW_AGREEMENT: "low_view_agreement",
    HIGH_VIEW_VARIANCE: "high_view_variance",
    TEACHER_STUDENT_DISAGREEMENT: "teacher_student_disagreement",
    PROTOTYPE_MISMATCH: "prototype_mismatch",
    CLASS_QUOTA: "class_quota",
    HUMAN_LABEL: "human_label_precedence",
    NON_TRAIN_SECTION: "non_train_section",
    NEW_PIXEL_CAP: "new_pixel_cap",
}


@dataclass(frozen=True)
class PseudoBank:
    directory: Path
    labels: Path
    weights: Path
    accepted: Path
    confidence: Path
    entropy: Path
    variance: Path
    agreement: Path
    prototype_similarity: Path
    top2_label: Path
    top2_probability: Path
    reject_reason: Path
    manifest: Path

    @classmethod
    def from_directory(cls, directory: str | Path) -> "PseudoBank":
        directory = Path(directory)
        return cls(
            directory=directory,
            labels=directory / "labels.npy",
            weights=directory / "weights.npy",
            accepted=directory / "accepted_mask.npy",
            confidence=directory / "confidence.npy",
            entropy=directory / "entropy.npy",
            variance=directory / "view_variance.npy",
            agreement=directory / "view_agreement.npy",
            prototype_similarity=directory / "prototype_similarity.npy",
            top2_label=directory / "top2_label.npy",
            top2_probability=directory / "top2_probability.npy",
            reject_reason=directory / "reject_reason.npy",
            manifest=directory / "pseudo_manifest.json",
        )


def scheduled_threshold(config: dict[str, Any], epoch: int, total_epochs: int) -> float:
    start = float(config["threshold_start"])
    end = float(config["threshold_end"])
    fraction = min(1.0, max(0.0, float(epoch) / max(total_epochs - 1, 1)))
    return max(float(config["threshold_floor"]), start + fraction * (end - start))


def _create_arrays(bank: PseudoBank, shape: tuple[int, int, int]) -> dict[str, np.memmap]:
    bank.directory.mkdir(parents=True, exist_ok=True)
    arrays = {
        "labels": open_memmap(bank.labels, mode="w+", dtype=np.int8, shape=shape),
        "weights": open_memmap(bank.weights, mode="w+", dtype=np.float16, shape=shape),
        "score": open_memmap(
            bank.directory / "selection_score.npy", mode="w+", dtype=np.float32, shape=shape
        ),
        "accepted": open_memmap(bank.accepted, mode="w+", dtype=np.uint8, shape=shape),
        "confidence": open_memmap(bank.confidence, mode="w+", dtype=np.float16, shape=shape),
        "entropy": open_memmap(bank.entropy, mode="w+", dtype=np.float16, shape=shape),
        "variance": open_memmap(bank.variance, mode="w+", dtype=np.float16, shape=shape),
        "agreement": open_memmap(bank.agreement, mode="w+", dtype=np.float16, shape=shape),
        "prototype": open_memmap(
            bank.prototype_similarity, mode="w+", dtype=np.float16, shape=shape
        ),
        "top2_label": open_memmap(bank.top2_label, mode="w+", dtype=np.int8, shape=shape),
        "top2_probability": open_memmap(
            bank.top2_probability, mode="w+", dtype=np.float16, shape=shape
        ),
        "reject": open_memmap(bank.reject_reason, mode="w+", dtype=np.uint16, shape=shape),
    }
    arrays["labels"][:] = -1
    arrays["weights"][:] = 0.0
    arrays["score"][:] = -1.0
    arrays["accepted"][:] = 0
    arrays["confidence"][:] = 0.0
    arrays["entropy"][:] = 1.0
    arrays["variance"][:] = 1.0
    arrays["agreement"][:] = 0.0
    arrays["prototype"][:] = 0.0
    arrays["top2_label"][:] = -1
    arrays["top2_probability"][:] = 0.0
    arrays["reject"][:] = NON_TRAIN_SECTION
    return arrays


def _class_thresholds(config: dict[str, Any], threshold: float, classes: int) -> np.ndarray:
    offsets = np.asarray(
        config.get("class_threshold_offsets", [0.0] * classes), dtype=np.float32
    )
    if len(offsets) != classes:
        raise ValueError("class_threshold_offsets does not match class count")
    return np.clip(threshold + offsets, float(config["threshold_floor"]), 0.999)


def _count_by_class(
    labels: np.ndarray,
    accepted: np.ndarray,
    indices: Iterable[int],
    classes: int,
) -> np.ndarray:
    counts = np.zeros(classes, dtype=np.int64)
    for index in indices:
        selected = np.asarray(accepted[index], dtype=bool)
        if selected.any():
            counts += np.bincount(
                np.asarray(labels[index])[selected].astype(np.int64), minlength=classes
            )[:classes]
    return counts


def _reject_lowest_for_class(
    arrays: dict[str, np.memmap],
    indices: tuple[int, ...],
    class_id: int,
    remove_count: int,
    reason: int,
) -> None:
    if remove_count <= 0:
        return
    bins = 2048
    histogram = np.zeros(bins, dtype=np.int64)
    for index in indices:
        selected = (arrays["accepted"][index] > 0) & (arrays["labels"][index] == class_id)
        if selected.any():
            scores = np.asarray(arrays["weights"][index], dtype=np.float32)[selected]
            histogram += np.bincount(
                np.minimum((scores * (bins - 1)).astype(np.int64), bins - 1),
                minlength=bins,
            )
    cumulative = np.cumsum(histogram)
    cutoff_bin = int(np.searchsorted(cumulative, remove_count, side="left"))
    removed_before = int(cumulative[cutoff_bin - 1]) if cutoff_bin > 0 else 0
    remaining_at_cutoff = remove_count - removed_before
    for index in indices:
        selected = (arrays["accepted"][index] > 0) & (arrays["labels"][index] == class_id)
        score_bins = np.minimum(
            (np.asarray(arrays["weights"][index], dtype=np.float32) * (bins - 1)).astype(
                np.int64
            ),
            bins - 1,
        )
        reject = selected & (score_bins < cutoff_bin)
        if remaining_at_cutoff > 0:
            tied = np.flatnonzero(selected & (score_bins == cutoff_bin))
            take = tied[:remaining_at_cutoff]
            if len(take):
                reject.reshape(-1)[take] = True
                remaining_at_cutoff -= len(take)
        arrays["accepted"][index][reject] = 0
        arrays["weights"][index][reject] = 0.0
        arrays["labels"][index][reject] = -1
        arrays["reject"][index][reject] |= reason


def _apply_class_quotas(
    arrays: dict[str, np.memmap],
    indices: tuple[int, ...],
    classes: int,
    maximum_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    before = _count_by_class(arrays["labels"], arrays["accepted"], indices, classes)
    if maximum_fraction >= 1.0:
        return before, before.copy()
    total = int(before.sum())
    for class_id, count in enumerate(before):
        other = total - int(count)
        cap = int(math.floor(maximum_fraction * other / max(1.0 - maximum_fraction, 1e-8)))
        if int(count) > cap:
            _reject_lowest_for_class(
                arrays, indices, class_id, int(count) - max(cap, 0), CLASS_QUOTA
            )
    after = _count_by_class(arrays["labels"], arrays["accepted"], indices, classes)
    return before, after


def _apply_new_pixel_cap(
    arrays: dict[str, np.memmap],
    indices: tuple[int, ...],
    previous_bank: PseudoBank | None,
    maximum_new_pixels: int,
) -> tuple[int, int]:
    """Keep only the highest-weight newly accepted pixels in a refresh."""
    previous = (
        np.load(previous_bank.accepted, mmap_mode="r")
        if previous_bank is not None and previous_bank.accepted.is_file()
        else None
    )
    new_count = 0
    bins = 2048
    histogram = np.zeros(bins, dtype=np.int64)
    for index in indices:
        selected = np.asarray(arrays["accepted"][index], dtype=bool)
        if previous is not None:
            selected &= np.asarray(previous[index]) == 0
        new_count += int(selected.sum())
        if selected.any():
            scores = np.asarray(arrays["weights"][index], dtype=np.float32)[selected]
            histogram += np.bincount(
                np.minimum((scores * (bins - 1)).astype(np.int64), bins - 1),
                minlength=bins,
            )
    remove_count = max(0, new_count - max(0, int(maximum_new_pixels)))
    if remove_count == 0:
        return new_count, new_count
    cumulative = np.cumsum(histogram)
    cutoff_bin = int(np.searchsorted(cumulative, remove_count, side="left"))
    removed_before = int(cumulative[cutoff_bin - 1]) if cutoff_bin > 0 else 0
    remaining_at_cutoff = remove_count - removed_before
    for index in indices:
        selected = np.asarray(arrays["accepted"][index], dtype=bool)
        if previous is not None:
            selected &= np.asarray(previous[index]) == 0
        score_bins = np.minimum(
            (np.asarray(arrays["weights"][index], dtype=np.float32) * (bins - 1)).astype(
                np.int64
            ),
            bins - 1,
        )
        reject = selected & (score_bins < cutoff_bin)
        if remaining_at_cutoff > 0:
            tied = np.flatnonzero(selected & (score_bins == cutoff_bin))
            take = tied[:remaining_at_cutoff]
            if len(take):
                reject.reshape(-1)[take] = True
                remaining_at_cutoff -= len(take)
        arrays["accepted"][index][reject] = 0
        arrays["weights"][index][reject] = 0.0
        arrays["labels"][index][reject] = -1
        arrays["reject"][index][reject] |= NEW_PIXEL_CAP
    return new_count, new_count - remove_count


@torch.inference_mode()
def generate_pseudo_bank(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    loader,
    sparse_labels: np.ndarray,
    shape: tuple[int, int, int],
    train_indices: Iterable[int],
    prototypes: torch.Tensor | None,
    prototype_counts: torch.Tensor | None,
    config: dict[str, Any],
    output_directory: str | Path,
    epoch: int,
    total_epochs: int,
    device: torch.device,
    temperature: float = 1.0,
    previous_bank: PseudoBank | None = None,
) -> PseudoBank:
    teacher.eval()
    student.eval()
    bank = PseudoBank.from_directory(output_directory)
    arrays = _create_arrays(bank, shape)
    train_indices = tuple(sorted(int(value) for value in train_indices))
    classes = 6
    threshold = scheduled_threshold(config, epoch, total_epochs)
    thresholds = _class_thresholds(config, threshold, classes)
    tta_views = int(config["tta_views"])
    entropy_max = float(config["maximum_normalized_entropy"])
    variance_max = float(config["maximum_view_variance"])
    agreement_min = float(config["minimum_view_agreement"])
    prototype_min = float(config.get("minimum_prototype_similarity", 0.0))
    variance_scale = max(float(config.get("variance_weight_scale", 0.02)), 1e-8)
    use_student_agreement = bool(config.get("require_teacher_student_agreement", True))
    height, width = shape[-2:]
    for batch in loader:
        inputs = batch[0].to(device, non_blocking=True)
        section_indices = batch[5].cpu().numpy().astype(int)
        window_starts = (
            batch[6].cpu().numpy().astype(int)
            if len(batch) > 6
            else np.zeros(len(section_indices), dtype=int)
        )
        window_heights = (
            batch[7].cpu().numpy().astype(int)
            if len(batch) > 7
            else np.full(len(section_indices), inputs.shape[-2], dtype=int)
        )
        probabilities = []
        feature_views = []
        for view in range(tta_views):
            view_inputs, flipped, _ = make_tta_view(inputs, view)
            logits, features = forward_logits_features(teacher, view_inputs)
            probabilities.append(
                invert_tta(torch.softmax(logits.float() / temperature, dim=1), flipped)
            )
            feature_views.append(invert_tta(F.normalize(features.float(), dim=1), flipped))
        probability_stack = torch.stack(probabilities)
        mean_probability = probability_stack.mean(dim=0)
        mean_features = F.normalize(torch.stack(feature_views).mean(dim=0), dim=1)
        confidence, labels = mean_probability.max(dim=1)
        top2 = mean_probability.topk(2, dim=1)
        entropy = -(
            mean_probability.clamp_min(1e-8) * mean_probability.clamp_min(1e-8).log()
        ).sum(dim=1) / math.log(classes)
        variance = probability_stack.var(dim=0, unbiased=False).mean(dim=1)
        view_predictions = probability_stack.argmax(dim=2)
        agreement = (view_predictions == labels[None]).float().mean(dim=0)
        student_prediction = student(inputs).argmax(dim=1)
        student_agreement = student_prediction == labels
        if prototypes is not None:
            similarities = torch.einsum(
                "bchw,kc->bkhw", mean_features, F.normalize(prototypes.to(device), dim=1)
            )
            predicted_similarity = similarities.gather(1, labels[:, None]).squeeze(1)
            predicted_similarity = (predicted_similarity + 1.0) * 0.5
            if prototype_counts is not None:
                supported = prototype_counts.to(device)[labels] > 0
            else:
                supported = torch.ones_like(labels, dtype=torch.bool)
        else:
            predicted_similarity = torch.ones_like(confidence)
            supported = torch.ones_like(labels, dtype=torch.bool)
        class_threshold = torch.as_tensor(thresholds, device=device)[labels]
        reason = torch.zeros_like(labels, dtype=torch.int32)
        reason |= (confidence < class_threshold).int() * LOW_CONFIDENCE
        if config.get("reliability_gate", True):
            reason |= (entropy > entropy_max).int() * HIGH_ENTROPY
            reason |= (agreement < agreement_min).int() * LOW_VIEW_AGREEMENT
            reason |= (variance > variance_max).int() * HIGH_VIEW_VARIANCE
        if use_student_agreement:
            reason |= (~student_agreement).int() * TEACHER_STUDENT_DISAGREEMENT
        if prototypes is not None and config.get("prototype_gate", True):
            reason |= (
                (predicted_similarity < prototype_min) | (~supported)
            ).int() * PROTOTYPE_MISMATCH
        composite = confidence.clone()
        if config.get("reliability_weight", True):
            composite *= (
                agreement
                * (1.0 - entropy).clamp_min(0.0)
                * torch.exp(-variance / variance_scale)
            )
        if config.get("prototype_weight", True):
            composite *= predicted_similarity
        for offset, section_index in enumerate(section_indices):
            row_start = int(window_starts[offset])
            native_height = min(int(window_heights[offset]), height - row_start)
            row_stop = row_start + native_height
            section_reason = (
                reason[offset, :native_height, :width].cpu().numpy().astype(np.uint16)
            )
            human = np.asarray(sparse_labels[section_index, row_start:row_stop]) >= 0
            section_reason[human] |= HUMAN_LABEL
            accepted = section_reason == 0
            section_labels = (
                labels[offset, :native_height, :width].cpu().numpy().astype(np.int8)
            )
            section_labels[~accepted] = -1
            target = np.s_[section_index, row_start:row_stop, :width]
            candidate_score = composite[offset, :native_height, :width].cpu().numpy()
            current_score = np.asarray(arrays["score"][target], dtype=np.float32)
            # Compare the same score. A valid accepted candidate precedes a rejected one.
            previous_accepted = np.asarray(arrays["accepted"][target], dtype=bool)
            replace = (accepted & ~previous_accepted) | (
                (accepted == previous_accepted) & (candidate_score > current_score)
            )
            score_target = np.asarray(arrays["score"][target]).copy()
            score_target[replace] = candidate_score[replace]
            arrays["score"][target] = score_target
            # Among accepted candidates, overlaps keep the highest composite-score prediction.
            if np.any(replace):
                labels_target = np.asarray(arrays["labels"][target], dtype=np.int8)
                accepted_target = np.asarray(arrays["accepted"][target], dtype=np.uint8)
                weights_target = np.asarray(arrays["weights"][target], dtype=np.float16)
                confidence_target = np.asarray(arrays["confidence"][target], dtype=np.float16)
                entropy_target = np.asarray(arrays["entropy"][target], dtype=np.float16)
                variance_target = np.asarray(arrays["variance"][target], dtype=np.float16)
                agreement_target = np.asarray(arrays["agreement"][target], dtype=np.float16)
                prototype_target = np.asarray(arrays["prototype"][target], dtype=np.float16)
                top2_label_target = np.asarray(arrays["top2_label"][target], dtype=np.int8)
                top2_probability_target = np.asarray(
                    arrays["top2_probability"][target], dtype=np.float16
                )
                reject_target = np.asarray(arrays["reject"][target], dtype=np.uint16)
                labels_target[replace] = section_labels[replace]
                accepted_target[replace] = accepted[replace].astype(np.uint8)
                weights_target[replace] = (candidate_score * accepted)[replace].astype(
                    np.float16
                )
                confidence_target[replace] = (
                    confidence[offset, :native_height, :width]
                    .cpu()
                    .numpy()[replace]
                    .astype(np.float16)
                )
                entropy_target[replace] = (
                    entropy[offset, :native_height, :width]
                    .cpu()
                    .numpy()[replace]
                    .astype(np.float16)
                )
                variance_target[replace] = (
                    variance[offset, :native_height, :width]
                    .cpu()
                    .numpy()[replace]
                    .astype(np.float16)
                )
                agreement_target[replace] = (
                    agreement[offset, :native_height, :width]
                    .cpu()
                    .numpy()[replace]
                    .astype(np.float16)
                )
                prototype_target[replace] = (
                    predicted_similarity[offset, :native_height, :width]
                    .cpu()
                    .numpy()[replace]
                    .astype(np.float16)
                )
                top2_label_target[replace] = (
                    top2.indices[offset, 1, :native_height, :width]
                    .cpu()
                    .numpy()[replace]
                    .astype(np.int8)
                )
                top2_probability_target[replace] = (
                    top2.values[offset, 1, :native_height, :width]
                    .cpu()
                    .numpy()[replace]
                    .astype(np.float16)
                )
                reject_target[replace] = section_reason[replace]
                arrays["labels"][target] = labels_target
                arrays["accepted"][target] = accepted_target
                arrays["weights"][target] = weights_target
                arrays["confidence"][target] = confidence_target
                arrays["entropy"][target] = entropy_target
                arrays["variance"][target] = variance_target
                arrays["agreement"][target] = agreement_target
                arrays["prototype"][target] = prototype_target
                arrays["top2_label"][target] = top2_label_target
                arrays["top2_probability"][target] = top2_probability_target
                arrays["reject"][target] = reject_target
    total_train_pixels = len(train_indices) * height * width
    configured_cap = config.get("maximum_new_pixels_per_refresh")
    fractional_cap = int(
        math.floor(
            total_train_pixels
            * float(config.get("maximum_new_pixel_fraction_per_refresh", 1.0))
        )
    )
    new_pixel_cap = (
        min(fractional_cap, int(configured_cap))
        if configured_cap is not None
        else fractional_cap
    )
    new_before_cap, new_after_cap = _apply_new_pixel_cap(
        arrays, train_indices, previous_bank, new_pixel_cap
    )
    before_quota, after_quota = _apply_class_quotas(
        arrays,
        train_indices,
        classes,
        float(config["maximum_class_fraction"]),
    )
    for values in arrays.values():
        values.flush()
    accepted_pixels = int(after_quota.sum())
    reason_counts = {}
    for bit, name in REJECT_REASON_NAMES.items():
        count = 0
        for index in train_indices:
            count += int(((arrays["reject"][index] & bit) != 0).sum())
        reason_counts[name] = count
    section_records = []
    for index in train_indices:
        selected = np.asarray(arrays["accepted"][index], dtype=bool)
        counts = (
            np.bincount(np.asarray(arrays["labels"][index])[selected], minlength=classes)
            if selected.any()
            else np.zeros(classes, dtype=np.int64)
        )
        section_reason_counts = {
            name: int(((np.asarray(arrays["reject"][index]) & bit) != 0).sum())
            for bit, name in REJECT_REASON_NAMES.items()
        }
        section_records.append(
            {
                "sample_id": f"development:inline:{index:06d}",
                "section_index": index,
                "accepted_pixels": int(selected.sum()),
                "coverage": float(selected.mean()),
                "class_counts": counts.astype(int).tolist(),
                "mean_confidence": (
                    float(
                        np.asarray(arrays["confidence"][index], dtype=np.float32)[
                            selected
                        ].mean()
                    )
                    if selected.any()
                    else None
                ),
                "mean_normalized_entropy": (
                    float(
                        np.asarray(arrays["entropy"][index], dtype=np.float32)[selected].mean()
                    )
                    if selected.any()
                    else None
                ),
                "mean_view_variance": (
                    float(
                        np.asarray(arrays["variance"][index], dtype=np.float32)[selected].mean()
                    )
                    if selected.any()
                    else None
                ),
                "reject_reason_counts": section_reason_counts,
            }
        )
    manifest = {
        **transition_statistics(arrays, train_indices, sparse_labels, previous_bank),
        "score_policy": "accepted_first_then_composite_fp32",
        "schema_version": 2,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "generation_epoch": int(epoch),
        "model_version": state_dict_sha256(teacher.state_dict()),
        "teacher": "ema",
        "temperature": float(temperature),
        "tta_views": tta_views,
        "global_threshold": threshold,
        "class_thresholds": thresholds.astype(float).tolist(),
        "accepted_pixels": accepted_pixels,
        "coverage": accepted_pixels / max(total_train_pixels, 1),
        "class_counts_before_quota": before_quota.astype(int).tolist(),
        "class_counts_after_quota": after_quota.astype(int).tolist(),
        "new_pixels_before_cap": new_before_cap,
        "new_pixels_after_cap": new_after_cap,
        "maximum_new_pixels_per_refresh": new_pixel_cap,
        "reject_reason_counts": reason_counts,
        "reject_reason_codes": {str(key): value for key, value in REJECT_REASON_NAMES.items()},
        "train_indices": list(train_indices),
        "sections": section_records,
        "previous_bank": str(previous_bank.directory) if previous_bank else None,
    }
    atomic_json(bank.manifest, manifest)
    with (bank.directory / "pseudo_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for record in section_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return bank
