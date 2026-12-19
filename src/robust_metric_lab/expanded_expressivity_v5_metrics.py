"""Fifth-generation expressivity probes (E47), self-designed pattern geometry.

Unlike E46's ECoM3-style raw Hamming logdet, the five metrics here are computed
on the per-layer binary activation-pattern matrix directly, without using the
ECoM3 Hamming logdet or kernel logdet formulation:

* class-centroid margin: distance to own-class centroid minus nearest other
  class centroid;
* 1-nearest-neighbour Hamming margin: nearest same-class versus nearest
  different-class normalised Hamming distance;
* class explained variance R^2 of binary activation patterns;
* mean per-bit binary entropy;
* participation-ratio effective rank of centred pattern singular values.

Each metric is computed per activation layer and averaged over layers with a
finite value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from .expanded_expressivity_v4_metrics import (
    _ActivationCapture,
    _fallback_conv_patterns,
)


EXPV5_METRIC_NAMES = (
    "expv5_pattern_layer_centroid_margin",
    "expv5_pattern_layer_knn_margin",
    "expv5_pattern_layer_class_r2",
    "expv5_pattern_layer_bit_entropy",
    "expv5_pattern_layer_rank_pr",
)


@dataclass(frozen=True)
class ExpandedExpressivityV5Result:
    pattern_layer_centroid_margin: float
    pattern_layer_knn_margin: float
    pattern_layer_class_r2: float
    pattern_layer_bit_entropy: float
    pattern_layer_rank_pr: float
    num_samples: int
    num_activation_layers: int

    def to_metric_map(self) -> dict[str, float]:
        return {
            "expv5_pattern_layer_centroid_margin": self.pattern_layer_centroid_margin,
            "expv5_pattern_layer_knn_margin": self.pattern_layer_knn_margin,
            "expv5_pattern_layer_class_r2": self.pattern_layer_class_r2,
            "expv5_pattern_layer_bit_entropy": self.pattern_layer_bit_entropy,
            "expv5_pattern_layer_rank_pr": self.pattern_layer_rank_pr,
        }


def _layer_patterns(model: nn.Module, inputs: torch.Tensor) -> list[torch.Tensor]:
    """Return per-call activation patterns ``(N, width_l)`` as uint8 CPU tensors."""
    if inputs.ndim == 0 or int(inputs.shape[0]) == 0:
        return []
    model.eval()
    chunks: list[list[torch.Tensor]] = []
    with torch.no_grad():
        for start in range(0, int(inputs.shape[0]), 8):
            chunk = inputs[start : start + 8]
            with _ActivationCapture(model) as capture:
                model(chunk)
                outputs = list(capture.outputs)
            if not outputs:
                continue
            patterns = []
            for output in outputs:
                if not torch.is_tensor(output) or output.ndim < 2 or output.numel() == 0:
                    continue
                patterns.append(
                    (output.reshape(output.shape[0], -1) > 0).to(torch.uint8).cpu()
                )
            if patterns:
                chunks.append(patterns)
    if not chunks:
        fallback = _fallback_conv_patterns(model, inputs)
        return [fallback] if fallback.shape[1] > 0 else []

    # Activation call order is deterministic for a fixed architecture and input
    # batch, so align layers by forward-call index across batches.
    min_layers = min(len(chunk) for chunk in chunks)
    layers: list[torch.Tensor] = []
    for index in range(min_layers):
        pieces = [chunk[index] for chunk in chunks]
        widths = {int(piece.shape[1]) for piece in pieces}
        if len(widths) != 1:
            continue
        combined = torch.cat(pieces, dim=0)
        if combined.shape[1] > 0:
            layers.append(combined)
    if not layers:
        fallback = _fallback_conv_patterns(model, inputs)
        return [fallback] if fallback.shape[1] > 0 else []
    return layers


def _dot_matrix(patterns: torch.Tensor, chunk: int = 1_000_000) -> torch.Tensor:
    n, width = patterns.shape
    dots = torch.zeros((n, n), dtype=torch.float64)
    for start in range(0, width, chunk):
        piece = patterns[:, start : start + chunk].to(torch.float32)
        dots += (piece @ piece.T).to(torch.float64)
    return dots


def _finite_mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("nan")
    return float(sum(finite) / len(finite))


def _centroid_margin(patterns: torch.Tensor, labels: torch.Tensor) -> float:
    n, width = patterns.shape
    classes = torch.unique(labels)
    if n < 2 or width == 0 or len(classes) < 2:
        return float("nan")
    b = patterns.to(torch.float32)
    centroids = torch.stack(
        [b[labels == cls].mean(dim=0) for cls in classes], dim=0
    )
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
    if int(valid.sum()) == 0:
        return float("nan")
    return float((other[valid] - same[valid]).mean())


def _knn_margin(
    patterns: torch.Tensor, labels: torch.Tensor, dots: torch.Tensor
) -> float:
    n, width = patterns.shape
    if n < 2 or width == 0 or len(torch.unique(labels)) < 2:
        return float("nan")
    sums = patterns.sum(dim=1, dtype=torch.float64)
    distances = (sums[:, None] + sums[None, :] - 2.0 * dots).clamp(min=0.0)
    distances = distances / float(width)
    distances.fill_diagonal_(0.0)
    margins: list[float] = []
    for i in range(n):
        same_mask = labels == labels[i]
        same_mask = same_mask.clone()
        same_mask[i] = False
        other_mask = labels != labels[i]
        if not bool(same_mask.any()) or not bool(other_mask.any()):
            continue
        same = distances[i][same_mask].min()
        other = distances[i][other_mask].min()
        margins.append(float(other - same))
    if not margins:
        return float("nan")
    return float(sum(margins) / len(margins))


def _class_r2(patterns: torch.Tensor, labels: torch.Tensor) -> float:
    n, width = patterns.shape
    classes = torch.unique(labels)
    if n < 2 or width == 0 or len(classes) < 2:
        return float("nan")
    b = patterns.to(torch.float64)
    mean = b.mean(dim=0, keepdim=True)
    total = (b - mean).square().sum()
    if not math.isfinite(float(total)) or float(total) <= 1e-12:
        return float("nan")
    within = 0.0
    for cls in classes:
        subset = b[labels == cls]
        within += (subset - subset.mean(dim=0, keepdim=True)).square().sum()
    return float((total - within) / total)


def _bit_entropy(patterns: torch.Tensor) -> float:
    n, width = patterns.shape
    if n < 1 or width == 0:
        return float("nan")
    p = patterns.to(torch.float64).mean(dim=0).clamp(1e-9, 1.0 - 1e-9)
    h = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)) / math.log(2.0)
    return float(h.mean())


def _rank_participation(patterns: torch.Tensor, dots: torch.Tensor) -> float:
    n, width = patterns.shape
    if n < 1 or width == 0:
        return float("nan")
    b = patterns.to(torch.float64)
    mu = b.mean(dim=0)
    bmu = b @ mu
    mu2 = (mu * mu).sum()
    gram = dots - bmu[:, None] - bmu[None, :] + mu2
    gram = 0.5 * (gram + gram.T)
    try:
        values = torch.linalg.eigvalsh(gram).clamp(min=0.0)
    except Exception:
        scale = max(1.0, float(gram.diagonal().abs().max()))
        try:
            values = torch.linalg.eigvalsh(
                gram + torch.eye(n, dtype=gram.dtype) * (1e-8 * scale)
            ).clamp(min=0.0)
        except Exception:
            return float("nan")
    total = float(values.sum())
    denom = float((values * values).sum())
    if not math.isfinite(total) or total <= 1e-12 or denom <= 1e-24:
        return float("nan")
    return float(total * total / denom)


def compute_expanded_expressivity_v5_metrics(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> ExpandedExpressivityV5Result:
    n = int(inputs.shape[0])
    label_vec = torch.as_tensor(labels).detach().to("cpu").reshape(-1).to(torch.long)
    layers = _layer_patterns(model, inputs)
    centroid: list[float] = []
    knn: list[float] = []
    r2: list[float] = []
    entropy: list[float] = []
    rank: list[float] = []
    for patterns in layers:
        if patterns.shape[0] != label_vec.shape[0]:
            continue
        dots = _dot_matrix(patterns)
        centroid.append(_centroid_margin(patterns, label_vec))
        knn.append(_knn_margin(patterns, label_vec, dots))
        r2.append(_class_r2(patterns, label_vec))
        entropy.append(_bit_entropy(patterns))
        rank.append(_rank_participation(patterns, dots))
    return ExpandedExpressivityV5Result(
        pattern_layer_centroid_margin=_finite_mean(centroid),
        pattern_layer_knn_margin=_finite_mean(knn),
        pattern_layer_class_r2=_finite_mean(r2),
        pattern_layer_bit_entropy=_finite_mean(entropy),
        pattern_layer_rank_pr=_finite_mean(rank),
        num_samples=n,
        num_activation_layers=len(layers),
    )
