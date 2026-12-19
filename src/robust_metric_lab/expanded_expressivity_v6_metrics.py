"""Sixth-generation expressivity probes (E48), layer-balanced self-designed metrics.

All metrics are computed on per-call binary activation-pattern matrices
``(N, width_l)`` and averaged over layers with a finite value:

* silhouette in normalised Hamming distance space;
* normalised class-centroid margin (distance ratio rather than raw margin);
* k-NN label purity (k=5) of binary activation patterns;
* stable rank of the centred pattern Gram matrix;
* normalised spectral entropy of the centred pattern Gram matrix;
* per-layer signed raw Hamming logdet/width (E46-style decomposition, adapted);
* lower-quartile participation-ratio effective rank across layers;
* lower-quartile nearest-neighbour Hamming margin (pessimistic case);
* activation-pattern retention under a fixed random L_inf input perturbation;
* activation-pattern retention under an FGSM L_inf input perturbation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn

from .adv_excess_metric import fixed_random_linf
from .expressivity_metrics import _stable_eigvalsh, _stable_logdet
from .expanded_expressivity_v5_metrics import (
    _dot_matrix,
    _finite_mean,
    _layer_patterns,
    _rank_participation,
)


EXPV6_METRIC_NAMES = (
    "expv6_pattern_layer_silhouette",
    "expv6_pattern_layer_centroid_ratio",
    "expv6_pattern_layer_knn_purity",
    "expv6_pattern_layer_stable_rank",
    "expv6_pattern_layer_spectral_entropy_ratio",
    "expv6_pattern_layer_raw_logdet_norm_signed",
    "expv6_pattern_layer_rank_pr_q25",
    "expv6_pattern_layer_knn_margin_q25",
    "expv6_pattern_layer_noise_stability",
    "expv6_pattern_layer_adv_stability",
)


@dataclass(frozen=True)
class ExpandedExpressivityV6Result:
    pattern_layer_silhouette: float
    pattern_layer_centroid_ratio: float
    pattern_layer_knn_purity: float
    pattern_layer_stable_rank: float
    pattern_layer_spectral_entropy_ratio: float
    pattern_layer_raw_logdet_norm_signed: float
    pattern_layer_rank_pr_q25: float
    pattern_layer_knn_margin_q25: float
    pattern_layer_noise_stability: float
    pattern_layer_adv_stability: float
    num_samples: int
    num_activation_layers: int

    def to_metric_map(self) -> dict[str, float]:
        return {
            "expv6_pattern_layer_silhouette": self.pattern_layer_silhouette,
            "expv6_pattern_layer_centroid_ratio": self.pattern_layer_centroid_ratio,
            "expv6_pattern_layer_knn_purity": self.pattern_layer_knn_purity,
            "expv6_pattern_layer_stable_rank": self.pattern_layer_stable_rank,
            "expv6_pattern_layer_spectral_entropy_ratio": self.pattern_layer_spectral_entropy_ratio,
            "expv6_pattern_layer_raw_logdet_norm_signed": self.pattern_layer_raw_logdet_norm_signed,
            "expv6_pattern_layer_rank_pr_q25": self.pattern_layer_rank_pr_q25,
            "expv6_pattern_layer_knn_margin_q25": self.pattern_layer_knn_margin_q25,
            "expv6_pattern_layer_noise_stability": self.pattern_layer_noise_stability,
            "expv6_pattern_layer_adv_stability": self.pattern_layer_adv_stability,
        }


def _hamming_distances(
    patterns: torch.Tensor, dots: torch.Tensor, *, normalize: bool = True
) -> torch.Tensor:
    """Pairwise Hamming distances from a binary pattern matrix and its dot products."""
    n, width = patterns.shape
    if n < 1 or width < 1:
        return torch.empty((n, n), dtype=torch.float64)
    sums = patterns.sum(dim=1, dtype=torch.float64)
    distances = (sums[:, None] + sums[None, :] - 2.0 * dots).clamp(min=0.0)
    if normalize:
        distances = distances / float(width)
    distances.fill_diagonal_(0.0)
    return distances


def _silhouette(distances: torch.Tensor, labels: torch.Tensor) -> float:
    n = distances.shape[0]
    classes = torch.unique(labels)
    if n < 3 or len(classes) < 2:
        return float("nan")
    same = labels[:, None] == labels[None, :]
    same_counts = same.sum(dim=1) - 1
    valid_same = same_counts > 0
    a = (distances * same.to(distances.dtype)).sum(dim=1) / same_counts.clamp_min(1).to(
        distances.dtype
    )
    label_index = torch.searchsorted(classes, labels)
    onehot = torch.nn.functional.one_hot(label_index, num_classes=len(classes)).to(
        distances.dtype
    )
    class_counts = onehot.sum(dim=0).clamp_min(1)
    class_means = (onehot.T @ distances) / class_counts[:, None]
    own = onehot.T
    other_means = class_means.masked_fill(own.bool(), float("inf"))
    b = other_means.min(dim=0).values
    valid = valid_same & torch.isfinite(b)
    if not bool(valid.any()):
        return float("nan")
    denom = torch.maximum(a, b).clamp_min(1e-12)
    return float(((b - a) / denom)[valid].mean())


def _centroid_ratio(patterns: torch.Tensor, labels: torch.Tensor) -> float:
    n, width = patterns.shape
    classes = torch.unique(labels)
    if n < 2 or width == 0 or len(classes) < 2:
        return float("nan")
    b = patterns.to(torch.float32)
    centroids = torch.stack([b[labels == cls].mean(dim=0) for cls in classes], dim=0)
    b_norm2 = b.square().mean(dim=1)
    mu_norm2 = centroids.square().mean(dim=1)
    cross = (b @ centroids.T) / float(width)
    distances = (b_norm2[:, None] + mu_norm2[None, :] - 2.0 * cross).clamp(min=0.0)
    label_index = torch.searchsorted(classes, labels)
    rows = torch.arange(n)
    same = distances[rows, label_index]
    mask = torch.zeros_like(distances, dtype=torch.bool)
    mask[rows, label_index] = True
    other = distances.masked_fill(mask, float("inf")).min(dim=1).values
    valid = torch.isfinite(other)
    if not bool(valid.any()):
        return float("nan")
    ratio = (other - same) / (other + same + 1e-12)
    return float(ratio[valid].mean())


def _knn_purity(labels: torch.Tensor, distances: torch.Tensor, k: int = 5) -> float:
    n = distances.shape[0]
    if n < 2:
        return float("nan")
    k = min(k, n - 1)
    work = distances.clone()
    work.fill_diagonal_(float("inf"))
    indices = work.topk(k, dim=1, largest=False).indices
    same = labels[indices] == labels[:, None]
    return float(same.to(torch.float64).mean())


def _knn_margins(labels: torch.Tensor, distances: torch.Tensor) -> list[float]:
    n = distances.shape[0]
    margins: list[float] = []
    for i in range(n):
        same_mask = (labels == labels[i]).clone()
        same_mask[i] = False
        other_mask = labels != labels[i]
        if not bool(same_mask.any()) or not bool(other_mask.any()):
            continue
        same = distances[i][same_mask].min()
        other = distances[i][other_mask].min()
        margins.append(float(other - same))
    return margins


def _quantile(values: Iterable[float], q: float) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return float("nan")
    tensor = torch.tensor(finite, dtype=torch.float64)
    return float(torch.quantile(tensor, q))


def _centered_gram(patterns: torch.Tensor, dots: torch.Tensor) -> torch.Tensor:
    b = patterns.to(torch.float64)
    mu = b.mean(dim=0)
    bmu = b @ mu
    mu2 = (mu * mu).sum()
    gram = dots - bmu[:, None] - bmu[None, :] + mu2
    return 0.5 * (gram + gram.T)


def _stable_rank(patterns: torch.Tensor, dots: torch.Tensor) -> float:
    n, width = patterns.shape
    if n < 1 or width == 0:
        return float("nan")
    gram = _centered_gram(patterns, dots)
    values = _stable_eigvalsh(gram)
    if values is None:
        return float("nan")
    values = values.clamp(min=0.0)
    top = float(values[-1])
    denom = top * top
    if not math.isfinite(top) or top <= 1e-12 or denom <= 1e-24:
        return float("nan")
    return float((values * values).sum() / denom)


def _spectral_entropy_ratio(patterns: torch.Tensor, dots: torch.Tensor) -> float:
    n, width = patterns.shape
    if n < 2 or width == 0:
        return float("nan")
    gram = _centered_gram(patterns, dots)
    values = _stable_eigvalsh(gram)
    if values is None:
        return float("nan")
    values = values.clamp(min=0.0)
    total = float(values.sum())
    if not math.isfinite(total) or total <= 1e-12:
        return float("nan")
    p = values / total
    entropy = float(-(p * torch.log(p.clamp_min(1e-30))).sum())
    return float(entropy / math.log(float(n)))


def _raw_logdet_norm_signed(patterns: torch.Tensor, dots: torch.Tensor) -> float:
    n, width = patterns.shape
    if n < 1 or width == 0:
        return float("nan")
    distances = _hamming_distances(patterns, dots, normalize=False)
    logdet = _stable_logdet(distances)
    if not math.isfinite(logdet):
        return float("nan")
    return float(-logdet / float(width))


def _pattern_retention(
    clean_layers: list[torch.Tensor], perturbed_layers: list[torch.Tensor]
) -> float:
    values: list[float] = []
    for clean, perturbed in zip(clean_layers, perturbed_layers):
        if clean.shape != perturbed.shape or clean.numel() == 0:
            continue
        retention = (clean == perturbed).to(torch.float64).mean()
        values.append(float(retention))
    return _finite_mean(values)


def compute_expanded_expressivity_v6_metrics(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    *,
    epsilon: float = 8.0 / 255.0,
) -> ExpandedExpressivityV6Result:
    n = int(inputs.shape[0])
    label_vec = torch.as_tensor(labels).detach().to("cpu").reshape(-1).to(torch.long)
    layers = _layer_patterns(model, inputs)

    silhouette: list[float] = []
    centroid_ratio: list[float] = []
    purity: list[float] = []
    stable_rank: list[float] = []
    spectral_entropy: list[float] = []
    raw_logdet: list[float] = []
    rank_pr: list[float] = []
    knn_margin_q25: list[float] = []
    for patterns in layers:
        if patterns.shape[0] != label_vec.shape[0]:
            continue
        dots = _dot_matrix(patterns)
        distances = _hamming_distances(patterns, dots, normalize=True)
        silhouette.append(_silhouette(distances, label_vec))
        centroid_ratio.append(_centroid_ratio(patterns, label_vec))
        purity.append(_knn_purity(label_vec, distances))
        stable_rank.append(_stable_rank(patterns, dots))
        spectral_entropy.append(_spectral_entropy_ratio(patterns, dots))
        raw_logdet.append(_raw_logdet_norm_signed(patterns, dots))
        rank_pr.append(_rank_participation(patterns, dots))
        knn_margin_q25.append(_quantile(_knn_margins(label_vec, distances), 0.25))

    noise_stability = float("nan")
    adv_stability = float("nan")
    try:
        noisy_inputs = fixed_random_linf(
            inputs.detach(), epsilon, tuple(range(n))
        )
        noisy_layers = _layer_patterns(model, noisy_inputs)
        noise_stability = _pattern_retention(layers, noisy_layers)
    except Exception:
        noise_stability = float("nan")
    try:
        from .attacks import make_adversarial

        adv_inputs = make_adversarial(
            model, inputs, label_vec.to(inputs.device), "fgsm", epsilon, pgd_steps=1
        )
        adv_layers = _layer_patterns(model, adv_inputs)
        adv_stability = _pattern_retention(layers, adv_layers)
    except Exception:
        adv_stability = float("nan")

    return ExpandedExpressivityV6Result(
        pattern_layer_silhouette=_finite_mean(silhouette),
        pattern_layer_centroid_ratio=_finite_mean(centroid_ratio),
        pattern_layer_knn_purity=_finite_mean(purity),
        pattern_layer_stable_rank=_finite_mean(stable_rank),
        pattern_layer_spectral_entropy_ratio=_finite_mean(spectral_entropy),
        pattern_layer_raw_logdet_norm_signed=_finite_mean(raw_logdet),
        pattern_layer_rank_pr_q25=_quantile(rank_pr, 0.25),
        pattern_layer_knn_margin_q25=_finite_mean(knn_margin_q25),
        pattern_layer_noise_stability=noise_stability,
        pattern_layer_adv_stability=adv_stability,
        num_samples=n,
        num_activation_layers=len(layers),
    )
