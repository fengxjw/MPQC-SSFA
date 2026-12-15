"""Independent implementations of cited method mechanisms; F3 adaptations."""

import math
import torch
from torch.nn import functional as F


def supervised_loss(logits, labels, smoothing=0.0):
    valid = labels >= 0
    if not valid.any():
        return logits.sum() * 0
    logp = logits.float().log_softmax(1)
    nll = -logp.gather(1, labels.clamp_min(0)[:, None]).squeeze(1)
    # CONSS Eq.3: epsilon/(C-1) on OTHER classes, not PyTorch epsilon/C.
    if smoothing:
        other = (-logp.sum(1) - nll) / (logits.shape[1] - 1)
        nll = (1 - smoothing) * nll + smoothing * other
    return nll[valid].mean()


def soft_consistency(logits, teacher_probabilities, valid):
    mse = (logits.float().softmax(1) - teacher_probabilities.detach()).square().mean(1)
    return (mse * valid).sum() / valid.sum().clamp_min(1)


def strong_view(inputs, cfg):
    lo, hi = cfg["amplitude_scale_range"]
    scale = torch.empty((len(inputs), 1, 1, 1), device=inputs.device).uniform_(lo, hi)
    output = inputs * scale + torch.randn_like(inputs) * cfg["strong_noise_std"]
    fraction = cfg["local_mask_fraction"]
    if fraction > 0:
        h, w = inputs.shape[-2:]
        mh, mw = max(1, int(h * math.sqrt(fraction))), max(1, int(w * math.sqrt(fraction)))
        for i in range(len(inputs)):
            top = int(torch.randint(h - mh + 1, (), device=inputs.device))
            left = int(torch.randint(w - mw + 1, (), device=inputs.device))
            output[i, :, top : top + mh, left : left + mw] = 0
    return output


def aligned_geometry(inputs, labels, valid, cfg):
    # Shared lateral transforms only. No depth flip, cyclic shift, polarity change.
    inputs, labels, valid = inputs.clone(), labels.clone(), valid.clone()
    maximum = int(cfg["lateral_shift_max"])
    for i in range(len(inputs)):
        if torch.rand((), device=inputs.device) < cfg["lateral_flip_probability"]:
            inputs[i] = inputs[i].flip(-2)
            labels[i] = labels[i].flip(-2)
            valid[i] = valid[i].flip(-2)
        shift = int(torch.randint(-maximum, maximum + 1, (), device=inputs.device))
        if shift:
            for tensor, fill in ((inputs, 0), (labels, -1), (valid, False)):
                source = tensor[i].clone()
                tensor[i].fill_(fill)
                if shift > 0:
                    tensor[i, ..., shift:, :] = source[..., :-shift, :]
                else:
                    tensor[i, ..., :shift, :] = source[..., -shift:, :]
    return inputs, labels, valid


def conss_contrast(features, probabilities, labels, valid, cfg):
    """CONSS dual-level regions + similarity-weighted negative-class sampling.

    Label truth from L only. U uses predicted classes. The positive and negative
    keys are detached. Query gradients reach the projection layer.
    A graph-connected zero handles empty pools on the current device.
    """
    probabilities = probabilities.detach().float()
    predicted_conf, predicted = probabilities.max(1)
    labeled = labels >= 0
    classes = torch.where(labeled, labels, predicted)
    reliability = valid & (labeled | (predicted_conf > cfg["weak_threshold"]))
    assigned_prob = probabilities.gather(1, classes.clamp_min(0)[:, None]).squeeze(1)
    values = features.float().permute(0, 2, 3, 1)
    strong, weak, centers = [], [], []
    for c in range(6):
        region = reliability & (classes == c)
        s = values[region & (assigned_prob > cfg["strong_threshold"])]
        q = values[region & (assigned_prob < cfg["strong_threshold"])]
        if len(s) and len(q):
            strong.append(s.detach())
            weak.append(q)
            centers.append(s.detach().mean(0))
    if len(strong) < 2:
        return features.sum() * 0, len(strong)
    centers = torch.stack(centers)
    losses = []
    for i, queries in enumerate(weak):
        query = queries[
            torch.randint(len(queries), (cfg["num_queries"],), device=values.device)
        ]
        others = [j for j in range(len(strong)) if j != i]
        similarities = F.cosine_similarity(centers[i][None], centers[others], dim=1)
        distribution = (similarities / cfg["temperature"]).softmax(0)
        draw = torch.multinomial(
            distribution, cfg["num_queries"] * cfg["num_negatives"], replacement=True
        )
        negatives = torch.empty((len(draw), values.shape[-1]), device=values.device)
        for j, pool_index in enumerate(others):
            mask = draw == j
            pool = strong[pool_index]
            negatives[mask] = pool[
                torch.randint(len(pool), (int(mask.sum()),), device=values.device)
            ]
        negatives = negatives.reshape(cfg["num_queries"], cfg["num_negatives"], -1)
        positive = centers[i][None, None].expand(cfg["num_queries"], 1, -1)
        logits = F.cosine_similarity(query[:, None], torch.cat((positive, negatives), 1), dim=2)
        losses.append(
            F.cross_entropy(
                logits / cfg["temperature"],
                torch.zeros(len(query), dtype=torch.long, device=values.device),
            )
        )
    return torch.stack(losses).mean(), len(strong)
